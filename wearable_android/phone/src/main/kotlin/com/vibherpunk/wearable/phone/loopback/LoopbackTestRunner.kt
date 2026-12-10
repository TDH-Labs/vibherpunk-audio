package com.vibherpunk.wearable.phone.loopback

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.SystemClock
import com.vibherpunk.wearable.opus.OpusCodec
import com.vibherpunk.wearable.phone.R
import com.vibherpunk.wearable.phone.net.BridgeWebSocketClient
import com.vibherpunk.wearable.phone.storage.RelayConfig
import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.protocol.OpusPacketCodec
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

data class LoopbackResult(
    val success: Boolean,
    val sessionId: String? = null,
    val userTranscript: String = "",
    val assistantText: String = "",
    val uplinkFrames: Int = 0,
    val downlinkFrames: Int = 0,
    val decodedSamples: Int = 0,
    val roundTripMs: Long = 0L,
    val error: String? = null,
)

/**
 * Built-in Bridge Loopback Test:
 * 1. Reads bundled 16 kHz mono WAV prompt (R.raw.loopback_prompt)
 * 2. Encodes 20 ms VOIP Opus frames via :opus NDK OpusCodec.Encoder
 * 3. Streams 9-byte-header audio_up packets + trailing silence to WSS bridge
 * 4. Receives tts.start, 24 kHz Opus audio_down packets, and tts.stop
 * 5. Decodes reply via :opus NDK OpusCodec.Decoder and plays back via AudioTrack
 */
class LoopbackTestRunner(
    private val context: Context,
    private val scope: CoroutineScope,
) {
    suspend fun run(config: RelayConfig, playAudio: Boolean = true): LoopbackResult =
        withContext(Dispatchers.IO) {
            if (!config.isPaired) {
                return@withContext LoopbackResult(
                    success = false,
                    error = "Configure WSS URL, token, and device_id before running loopback test",
                )
            }

            val pcm16 = readWavPcm16(context)
            val frameMs = 20
            val samplesPerFrame = OpusCodec.samplesPerFrame(OpusPacketCodec.UPLINK_SAMPLE_RATE, frameMs)

            val uplinkPackets = mutableListOf<ByteArray>()
            OpusCodec.Encoder(
                sampleRate = OpusPacketCodec.UPLINK_SAMPLE_RATE,
                channels = 1,
                frameMs = frameMs,
                bitrate = 24_000,
            ).use { enc ->
                var offset = 0
                while (offset < pcm16.size) {
                    val frame = ShortArray(samplesPerFrame)
                    val copyLen = minOf(samplesPerFrame, pcm16.size - offset)
                    System.arraycopy(pcm16, offset, frame, 0, copyLen)
                    uplinkPackets.add(enc.encode(frame))
                    offset += samplesPerFrame
                }
                // Append 1.2 s of Opus silence so Silero VAD + SmartTurn detect end-of-speech.
                val silenceFrame = ShortArray(samplesPerFrame)
                repeat(1200 / frameMs) {
                    uplinkPackets.add(enc.encode(silenceFrame))
                }
            }

            val readyDeferred = CompletableDeferred<ControlPlaneCodec.SessionReady>()
            val doneDeferred = CompletableDeferred<Unit>()
            val decoder = OpusCodec.Decoder(
                sampleRate = OpusPacketCodec.DOWNLINK_SAMPLE_RATE,
                channels = 1,
            )

            val decodedChunks = mutableListOf<ShortArray>()
            var userTranscript = ""
            var assistantText = ""
            var downlinkCount = 0
            var audioTrack: AudioTrack? = null

            val wsClient = BridgeWebSocketClient(scope)
            val tStartMs = SystemClock.elapsedRealtime()

            try {
                if (playAudio) {
                    val minBuf = AudioTrack.getMinBufferSize(
                        OpusPacketCodec.DOWNLINK_SAMPLE_RATE,
                        AudioFormat.CHANNEL_OUT_MONO,
                        AudioFormat.ENCODING_PCM_16BIT,
                    )
                    audioTrack = AudioTrack.Builder()
                        .setAudioAttributes(
                            AudioAttributes.Builder()
                                .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                                .build(),
                        )
                        .setAudioFormat(
                            AudioFormat.Builder()
                                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                                .setSampleRate(OpusPacketCodec.DOWNLINK_SAMPLE_RATE)
                                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                                .build(),
                        )
                        .setBufferSizeInBytes(maxOf(minBuf, 16_384))
                        .setTransferMode(AudioTrack.MODE_STREAM)
                        .build()
                    audioTrack.play()
                }

                wsClient.connect(
                    wssUrl = config.wssUrl,
                    token = config.token,
                    deviceId = config.deviceId,
                    frameMs = frameMs,
                    listener = object : BridgeWebSocketClient.Listener {
                        override fun onSessionReady(msg: ControlPlaneCodec.SessionReady) {
                            readyDeferred.complete(msg)
                        }

                        override fun onControlMessage(
                            rawText: String,
                            decoded: ControlPlaneCodec.ControlMessage,
                        ) {
                            when (decoded) {
                                is ControlPlaneCodec.Transcript -> {
                                    if (decoded.role == "user") {
                                        userTranscript = decoded.text
                                    } else {
                                        assistantText = decoded.text
                                    }
                                }
                                is ControlPlaneCodec.TtsStop -> {
                                    doneDeferred.complete(Unit)
                                }
                                else -> Unit
                            }
                        }

                        override fun onDownlinkAudio(packet: OpusPacketCodec.Packet, rawBytes: ByteArray) {
                            if (packet.header.frameType != OpusPacketCodec.FRAME_TYPE_AUDIO_DOWN) return
                            downlinkCount += 1
                            val pcmOut = decoder.decode(packet.opusPayload, maxFrameMs = 60)
                            decodedChunks.add(pcmOut)
                            audioTrack?.write(pcmOut, 0, pcmOut.size)
                        }

                        override fun onError(message: String) {
                            if (!readyDeferred.isCompleted) {
                                readyDeferred.completeExceptionally(IllegalStateException(message))
                            }
                            if (!doneDeferred.isCompleted) {
                                doneDeferred.completeExceptionally(IllegalStateException(message))
                            }
                        }
                    },
                )

                val ready = withTimeout(10_000L) { readyDeferred.await() }
                val uttId = ready.utteranceId
                var seq = 0
                val streamStart = SystemClock.elapsedRealtime()
                for (opus in uplinkPackets) {
                    val pkt = OpusPacketCodec.pack(
                        frameType = OpusPacketCodec.FRAME_TYPE_AUDIO_UP,
                        utteranceId = uttId,
                        seq = seq,
                        tsMs = SystemClock.elapsedRealtime() - streamStart,
                        opusPayload = opus,
                    )
                    wsClient.sendBinary(pkt)
                    seq = (seq + 1) and 0xFFFF
                    delay(10L)
                }

                withTimeout(20_000L) { doneDeferred.await() }
                val rttMs = SystemClock.elapsedRealtime() - tStartMs
                val totalDecoded = decodedChunks.sumOf { it.size }
                LoopbackResult(
                    success = downlinkCount > 0 && totalDecoded > 0,
                    sessionId = ready.sessionId,
                    userTranscript = userTranscript,
                    assistantText = assistantText,
                    uplinkFrames = uplinkPackets.size,
                    downlinkFrames = downlinkCount,
                    decodedSamples = totalDecoded,
                    roundTripMs = rttMs,
                )
            } catch (t: Throwable) {
                LoopbackResult(
                    success = false,
                    userTranscript = userTranscript,
                    assistantText = assistantText,
                    uplinkFrames = uplinkPackets.size,
                    downlinkFrames = downlinkCount,
                    decodedSamples = decodedChunks.sumOf { it.size },
                    roundTripMs = SystemClock.elapsedRealtime() - tStartMs,
                    error = t.message ?: t.javaClass.simpleName,
                )
            } finally {
                wsClient.disconnect()
                decoder.close()
                runCatching {
                    audioTrack?.stop()
                    audioTrack?.release()
                }
            }
        }

    private fun readWavPcm16(context: Context): ShortArray {
        val rawBytes = context.resources.openRawResource(R.raw.loopback_prompt).use { it.readBytes() }
        // Parse RIFF/WAVE chunks to locate the "data" chunk cleanly.
        var pos = 12
        var dataOffset = 44
        var dataSize = rawBytes.size - 44
        while (pos + 8 <= rawBytes.size) {
            val id = String(rawBytes, pos, 4)
            val chunkSize = ByteBuffer.wrap(rawBytes, pos + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
            if (id == "data") {
                dataOffset = pos + 8
                dataSize = minOf(chunkSize, rawBytes.size - dataOffset)
                break
            }
            pos += 8 + chunkSize + (chunkSize and 1)
        }
        val sampleCount = dataSize / 2
        val samples = ShortArray(sampleCount)
        ByteBuffer.wrap(rawBytes, dataOffset, sampleCount * 2)
            .order(ByteOrder.LITTLE_ENDIAN)
            .asShortBuffer()
            .get(samples)
        return samples
    }
}
