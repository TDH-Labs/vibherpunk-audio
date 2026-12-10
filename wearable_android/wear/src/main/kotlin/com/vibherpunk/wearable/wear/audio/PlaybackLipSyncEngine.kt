package com.vibherpunk.wearable.wear.audio

import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Client-side playback-locked PCM loudness lip-sync engine driving full-image-swap mouth frames.
 *
 * Indexes decoded 24 kHz PCM chunks by sample frame index against AudioTrack.getPlaybackHeadPosition()
 * for < 20 ms A/V lock, applies a -22 dBFS AGC floor, -42/-46 dBFS gate hysteresis, linear RMS
 * normalization so normal speech modulates across mid/wide/open rather than pinning wide-open,
 * 45 ms attack / 90 ms release smoothing, and atomic flush on tts.clear or barge-in.
 */
class PlaybackLipSyncEngine(
    private val capacity: Int = 256,
) {
    enum class MouthFrame {
        CLOSED,
        MID,
        WIDE,
        OPEN,
    }

    data class FrameRmsEntry(
        val startSample: Long,
        val endSample: Long,
        val rms: Float,
        val utteranceId: Int,
    )

    data class LipSyncOutput(
        val frame: MouthFrame,
        val openness: Float,
        val dbfs: Float,
        val gateOpen: Boolean,
        val rollingPeakDbfs: Float,
    )

    private val ring = arrayOfNulls<FrameRmsEntry>(capacity)
    private var writeIdx = 0
    private var count = 0

    @Volatile
    var activeUtteranceId: Int = 0
        private set

    private var rollingPeakDbfs: Float = AGC_FLOOR_DBFS
    private var gateOpen: Boolean = false
    private var smoothedOpen: Float = 0f

    @Synchronized
    fun enqueueDecodedPcm(
        pcm24k: ShortArray,
        startSample: Long,
        utteranceId: Int,
    ) {
        if (pcm24k.isEmpty()) return
        if (utteranceId < activeUtteranceId) return
        if (utteranceId > activeUtteranceId) {
            activeUtteranceId = utteranceId
        }
        val rms = computeRms(pcm24k)
        val entry = FrameRmsEntry(
            startSample = startSample,
            endSample = startSample + pcm24k.size.toLong(),
            rms = rms,
            utteranceId = utteranceId,
        )
        ring[writeIdx] = entry
        writeIdx = (writeIdx + 1) % capacity
        if (count < capacity) count++
    }

    @Synchronized
    fun sampleAtPlaybackHead(
        playbackHeadSample: Long,
        dtMs: Float,
    ): LipSyncOutput {
        val clampedDt = dtMs.coerceIn(1f, 200f)
        val matched = findEntryForSample(playbackHeadSample)
        val rms = matched?.rms ?: 0f
        val dbfs = linearRmsToDbfs(rms)

        // Decay rolling peak slowly (6 dB/sec) and clamp floor at -22 dBFS.
        val decayedPeak = rollingPeakDbfs - (6f * clampedDt / 1000f)
        rollingPeakDbfs = max(max(dbfs, decayedPeak), AGC_FLOOR_DBFS)

        // Gate hysteresis: open at >= -42 dBFS, close below -46 dBFS.
        gateOpen = if (gateOpen) {
            dbfs >= GATE_CLOSE_DBFS
        } else {
            dbfs >= GATE_OPEN_DBFS
        }

        val targetOpen = if (!gateOpen) {
            0f
        } else {
            val rollingPeakRms = dbfsToLinearRms(rollingPeakDbfs)
            (rms / rollingPeakRms).coerceIn(0f, 1f)
        }

        val tauMs = if (targetOpen > smoothedOpen) ATTACK_TAU_MS else RELEASE_TAU_MS
        val alpha = 1f - exp(-clampedDt / tauMs)
        smoothedOpen = (smoothedOpen + alpha * (targetOpen - smoothedOpen)).coerceIn(0f, 1f)

        val frame = when {
            !gateOpen && smoothedOpen < MID_OPEN_THRESHOLD -> MouthFrame.CLOSED
            smoothedOpen < MID_OPEN_THRESHOLD -> MouthFrame.CLOSED
            smoothedOpen < WIDE_OPEN_THRESHOLD -> MouthFrame.MID
            smoothedOpen < FULL_OPEN_THRESHOLD -> MouthFrame.WIDE
            else -> MouthFrame.OPEN
        }

        return LipSyncOutput(
            frame = frame,
            openness = smoothedOpen,
            dbfs = dbfs,
            gateOpen = gateOpen,
            rollingPeakDbfs = rollingPeakDbfs,
        )
    }

    @Synchronized
    fun flush(nextMinUtteranceId: Int? = null) {
        clearBuffer()
        if (nextMinUtteranceId != null && nextMinUtteranceId > activeUtteranceId) {
            activeUtteranceId = nextMinUtteranceId
        }
    }

    /**
     * Resets buffered audio and lowers/sets [activeUtteranceId] for a newly negotiated session
     * so reconnected sessions whose server utterance_id restarts at 1 are not dropped.
     */
    @Synchronized
    fun resetForSession(utteranceId: Int = 0) {
        clearBuffer()
        activeUtteranceId = utteranceId.coerceAtLeast(0)
    }

    private fun clearBuffer() {
        for (i in ring.indices) {
            ring[i] = null
        }
        writeIdx = 0
        count = 0
        gateOpen = false
        smoothedOpen = 0f
        rollingPeakDbfs = AGC_FLOOR_DBFS
    }

    @Synchronized
    fun bufferedCount(): Int = count

    private fun findEntryForSample(samplePos: Long): FrameRmsEntry? {
        if (count == 0) return null
        var best: FrameRmsEntry? = null
        for (i in 0 until count) {
            val idx = (writeIdx - 1 - i + capacity) % capacity
            val entry = ring[idx] ?: continue
            if (entry.utteranceId < activeUtteranceId) continue
            if (samplePos in entry.startSample until entry.endSample) {
                return entry
            }
            // Allow <= 10 ms look-behind tolerance if head just crossed boundary
            if (samplePos >= entry.endSample && samplePos - entry.endSample <= 240L) {
                if (best == null || entry.endSample > best.endSample) {
                    best = entry
                }
            }
        }
        return best
    }

    companion object {
        const val AGC_FLOOR_DBFS: Float = -22f
        const val GATE_OPEN_DBFS: Float = -42f
        const val GATE_CLOSE_DBFS: Float = -46f
        const val ATTACK_TAU_MS: Float = 45f
        const val RELEASE_TAU_MS: Float = 90f
        const val MID_OPEN_THRESHOLD: Float = 0.08f
        const val WIDE_OPEN_THRESHOLD: Float = 0.38f
        const val FULL_OPEN_THRESHOLD: Float = 0.72f

        fun computeRms(pcm: ShortArray): Float {
            if (pcm.isEmpty()) return 0f
            var sumSq = 0.0
            for (s in pcm) {
                val norm = s.toDouble() / 32768.0
                sumSq += norm * norm
            }
            return sqrt(sumSq / pcm.size).toFloat()
        }

        fun linearRmsToDbfs(rms: Float): Float {
            if (rms <= 1e-6f) return -120f
            return (20.0 * log10(rms.toDouble())).toFloat().coerceAtLeast(-120f)
        }

        fun dbfsToLinearRms(dbfs: Float): Float =
            10.0.pow(dbfs.toDouble() / 20.0).toFloat().coerceAtLeast(1e-6f)
    }
}
