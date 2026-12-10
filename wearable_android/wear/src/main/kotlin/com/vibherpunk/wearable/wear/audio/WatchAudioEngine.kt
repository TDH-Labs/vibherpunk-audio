package com.vibherpunk.wearable.wear.audio

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import com.vibherpunk.wearable.opus.OpusCodec
import com.vibherpunk.wearable.protocol.OpusPacketCodec
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Full-duplex Wear OS audio engine:
 * - 16 kHz mono AudioRecord (VOICE_COMMUNICATION) + AcousticEchoCanceler + NoiseSuppressor
 * - 24 kHz mono AudioTrack (PERFORMANCE_MODE_LOW_LATENCY) sharing AudioRecord.audioSessionId
 * - 20 ms NDK libopus encode/decode
 * - Playback-locked PCM RMS lip-sync ring buffer + local mic-RMS ear-perk/barge-in
 */
class WatchAudioEngine(
    private val context: Context,
    private val scope: CoroutineScope,
    val lipSyncEngine: PlaybackLipSyncEngine = PlaybackLipSyncEngine(),
    val micReactiveEngine: MicReactiveEngine = MicReactiveEngine(),
) {
    interface Listener {
        fun onEncodedUplinkPacket(packetBytes: ByteArray)
        fun onMicReaction(reaction: MicReactiveEngine.MicReaction)
        fun onVoiceBargeIn()
        fun onAudioError(message: String)
    }

    private val running = AtomicBoolean(false)
    private val micGateOpen = AtomicBoolean(true)
    private val isSpeakingState = AtomicBoolean(false)
    private val continuousBargeIn = AtomicBoolean(true)
    private val uplinkSeq = AtomicInteger(0)

    private var audioManager: AudioManager? = null
    private var previousAudioMode: Int = AudioManager.MODE_NORMAL
    private var audioRecord: AudioRecord? = null
    private var audioTrack: AudioTrack? = null
    private var aec: AcousticEchoCanceler? = null
    private var ns: NoiseSuppressor? = null
    private var encoder: OpusCodec.Encoder? = null
    private var decoder: OpusCodec.Decoder? = null
    private var captureJob: Job? = null

    @Volatile
    private var writtenDownlinkSamples: Long = 0L

    private val playbackLock = Any()

    @SuppressLint("MissingPermission")
    fun start(listener: Listener) {
        if (!running.compareAndSet(false, true)) return
        try {
            val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
            audioManager = am
            previousAudioMode = am.mode
            am.mode = AudioManager.MODE_IN_COMMUNICATION

            val recMinBytes = AudioRecord.getMinBufferSize(
                OpusPacketCodec.UPLINK_SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(320 * 2 * 4)

            val record = AudioRecord(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                OpusPacketCodec.UPLINK_SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                recMinBytes,
            )
            check(record.state == AudioRecord.STATE_INITIALIZED) {
                "AudioRecord failed to initialize"
            }
            audioRecord = record

            val sessionId = record.audioSessionId
            if (AcousticEchoCanceler.isAvailable()) {
                aec = AcousticEchoCanceler.create(sessionId)?.apply { enabled = true }
            }
            if (NoiseSuppressor.isAvailable()) {
                ns = NoiseSuppressor.create(sessionId)?.apply { enabled = true }
            }

            val trackMinBytes = AudioTrack.getMinBufferSize(
                OpusPacketCodec.DOWNLINK_SAMPLE_RATE,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(480 * 2 * 4)

            val trackBuilder = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(OpusPacketCodec.DOWNLINK_SAMPLE_RATE)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .build(),
                )
                .setBufferSizeInBytes(trackMinBytes)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setSessionId(sessionId)

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                trackBuilder.setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
            }

            val track = trackBuilder.build()
            check(track.state == AudioTrack.STATE_INITIALIZED) {
                "AudioTrack failed to initialize"
            }
            audioTrack = track
            writtenDownlinkSamples = 0L

            encoder = OpusCodec.Encoder(
                sampleRate = OpusPacketCodec.UPLINK_SAMPLE_RATE,
                channels = OpusPacketCodec.AUDIO_CHANNELS,
                frameMs = OpusPacketCodec.DEFAULT_FRAME_MS,
            )
            decoder = OpusCodec.Decoder(
                sampleRate = OpusPacketCodec.DOWNLINK_SAMPLE_RATE,
                channels = OpusPacketCodec.AUDIO_CHANNELS,
            )

            track.play()
            record.startRecording()

            captureJob = scope.launch(Dispatchers.IO) {
                val frameSamples = OpusCodec.samplesPerFrame(
                    OpusPacketCodec.UPLINK_SAMPLE_RATE,
                    OpusPacketCodec.DEFAULT_FRAME_MS,
                )
                val pcm = ShortArray(frameSamples)
                while (isActive && running.get()) {
                    val read = record.read(pcm, 0, frameSamples, AudioRecord.READ_BLOCKING)
                    if (read <= 0) continue
                    if (read < frameSamples) {
                        pcm.fill(0, read, frameSamples)
                    }

                    val speaking = isSpeakingState.get()
                    val reaction = micReactiveEngine.processMicFrame(
                        pcm16k = pcm,
                        dtMs = OpusPacketCodec.DEFAULT_FRAME_MS.toFloat(),
                        isSpeaking = speaking,
                        continuousBargeInEnabled = continuousBargeIn.get(),
                    )
                    listener.onMicReaction(reaction)
                    if (reaction.voiceBargeInTriggered) {
                        listener.onVoiceBargeIn()
                    }

                    if (micGateOpen.get()) {
                        val enc = encoder ?: continue
                        val opus = enc.encode(pcm)
                        val seq = uplinkSeq.getAndIncrement() and 0xFFFF
                        val packet = OpusPacketCodec.pack(
                            frameType = OpusPacketCodec.FRAME_TYPE_AUDIO_UP,
                            utteranceId = lipSyncEngine.activeUtteranceId,
                            seq = seq,
                            tsMs = System.currentTimeMillis(),
                            opusPayload = opus,
                        )
                        listener.onEncodedUplinkPacket(packet)
                    }
                }
            }
        } catch (t: Throwable) {
            listener.onAudioError("Audio engine start error: ${t.message}")
            stop()
        }
    }

    fun setMicTransmissionEnabled(enabled: Boolean) {
        micGateOpen.set(enabled)
    }

    fun setSpeaking(speaking: Boolean) {
        isSpeakingState.set(speaking)
    }

    fun setContinuousBargeIn(enabled: Boolean) {
        continuousBargeIn.set(enabled)
    }

    internal fun shouldAcceptDownlinkPacket(packet: OpusPacketCodec.Packet): Boolean =
        packet.header.utteranceId >= lipSyncEngine.activeUtteranceId

    fun writeDownlinkPacket(packetBytes: ByteArray) {
        if (!running.get()) return
        val packet = runCatching { OpusPacketCodec.unpack(packetBytes) }.getOrNull() ?: return
        if (!shouldAcceptDownlinkPacket(packet)) {
            return
        }
        synchronized(playbackLock) {
            val dec = decoder ?: return
            val track = audioTrack ?: return
            val pcm = runCatching { dec.decode(packet.opusPayload, maxFrameMs = 60) }.getOrNull() ?: return
            val startSample = writtenDownlinkSamples
            lipSyncEngine.enqueueDecodedPcm(pcm, startSample, packet.header.utteranceId)
            val written = track.write(pcm, 0, pcm.size, AudioTrack.WRITE_BLOCKING)
            if (written > 0) {
                writtenDownlinkSamples += written.toLong()
            }
        }
    }

    fun resetSession(utteranceId: Int) {
        synchronized(playbackLock) {
            lipSyncEngine.resetForSession(utteranceId)
            resetPlaybackTrackLocked()
        }
        isSpeakingState.set(false)
    }

    fun flushPlayback(nextMinUtteranceId: Int? = null) {
        synchronized(playbackLock) {
            lipSyncEngine.flush(nextMinUtteranceId)
            resetPlaybackTrackLocked()
        }
    }

    private fun resetPlaybackTrackLocked() {
        decoder?.reset()
        audioTrack?.let { track ->
            runCatching {
                track.pause()
                track.flush()
                writtenDownlinkSamples = 0L
                track.play()
            }
        }
    }

    fun getPlaybackHeadSample(): Long {
        val track = audioTrack ?: return 0L
        return track.playbackHeadPosition.toLong() and 0xFFFFFFFFL
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        captureJob?.cancel()
        captureJob = null
        synchronized(playbackLock) {
            runCatching { audioRecord?.stop() }
            runCatching { audioRecord?.release() }
            audioRecord = null

            runCatching {
                audioTrack?.pause()
                audioTrack?.flush()
                audioTrack?.release()
            }
            audioTrack = null

            runCatching { aec?.release() }
            aec = null
            runCatching { ns?.release() }
            ns = null

            runCatching { encoder?.close() }
            encoder = null
            runCatching { decoder?.close() }
            decoder = null
        }
        runCatching { audioManager?.mode = previousAudioMode }
        audioManager = null
        micReactiveEngine.reset()
        lipSyncEngine.flush()
    }
}
