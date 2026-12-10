package com.vibherpunk.wearable.wear.audio

import kotlin.math.exp
import kotlin.math.max

/**
 * Local mic-RMS ear-perk and listening-halo reaction (< 30 ms).
 *
 * Uses a 2 s adaptive noise floor + 150 ms hold, suppressed while state == speaking.
 * Also detects sustained voice barge-in while speaking in continuous_barge_in mode.
 */
class MicReactiveEngine {
    data class MicReaction(
        val earPerk: Boolean,
        val haloIntensity: Float,
        val micDbfs: Float,
        val noiseFloorDbfs: Float,
        val voiceBargeInTriggered: Boolean,
    )

    private var noiseFloorDbfs: Float = INITIAL_NOISE_FLOOR_DBFS
    private var holdRemainingMs: Float = 0f
    private var bargeInSpeechMs: Float = 0f
    private var bargeInCooldownMs: Float = 0f

    fun processMicFrame(
        pcm16k: ShortArray,
        dtMs: Float,
        isSpeaking: Boolean,
        continuousBargeInEnabled: Boolean,
    ): MicReaction {
        val clampedDt = dtMs.coerceIn(1f, 200f)
        val rms = PlaybackLipSyncEngine.computeRms(pcm16k)
        val dbfs = PlaybackLipSyncEngine.linearRmsToDbfs(rms)

        if (bargeInCooldownMs > 0f) {
            bargeInCooldownMs = max(0f, bargeInCooldownMs - clampedDt)
        }

        // Adapt 2 s noise floor only when not speaking and below speech-burst threshold.
        if (!isSpeaking && dbfs < noiseFloorDbfs + SPEECH_MARGIN_DB) {
            val alpha = 1f - exp(-clampedDt / NOISE_FLOOR_TAU_MS)
            noiseFloorDbfs = (noiseFloorDbfs + alpha * (dbfs - noiseFloorDbfs)).coerceIn(-75f, -35f)
        }

        if (isSpeaking) {
            holdRemainingMs = 0f
            var bargeIn = false
            if (continuousBargeInEnabled && bargeInCooldownMs <= 0f) {
                val bargeThreshold = max(noiseFloorDbfs + BARGE_IN_MARGIN_DB, BARGE_IN_FLOOR_DBFS)
                if (dbfs >= bargeThreshold) {
                    bargeInSpeechMs += clampedDt
                    if (bargeInSpeechMs >= BARGE_IN_MIN_HOLD_MS) {
                        bargeIn = true
                        bargeInSpeechMs = 0f
                        bargeInCooldownMs = BARGE_IN_COOLDOWN_MS
                    }
                } else {
                    bargeInSpeechMs = max(0f, bargeInSpeechMs - clampedDt * 0.5f)
                }
            } else {
                bargeInSpeechMs = 0f
            }
            return MicReaction(
                earPerk = false,
                haloIntensity = 0f,
                micDbfs = dbfs,
                noiseFloorDbfs = noiseFloorDbfs,
                voiceBargeInTriggered = bargeIn,
            )
        }

        bargeInSpeechMs = 0f
        val triggerThreshold = max(noiseFloorDbfs + SPEECH_MARGIN_DB, MIN_LISTEN_TRIGGER_DBFS)
        if (dbfs >= triggerThreshold) {
            holdRemainingMs = HOLD_MS
        } else {
            holdRemainingMs = max(0f, holdRemainingMs - clampedDt)
        }

        val active = holdRemainingMs > 0f
        val halo = if (active) {
            ((dbfs - triggerThreshold + 12f) / 24f).coerceIn(0.25f, 1f)
        } else {
            0f
        }

        return MicReaction(
            earPerk = active,
            haloIntensity = halo,
            micDbfs = dbfs,
            noiseFloorDbfs = noiseFloorDbfs,
            voiceBargeInTriggered = false,
        )
    }

    fun reset() {
        noiseFloorDbfs = INITIAL_NOISE_FLOOR_DBFS
        holdRemainingMs = 0f
        bargeInSpeechMs = 0f
        bargeInCooldownMs = 0f
    }

    companion object {
        const val INITIAL_NOISE_FLOOR_DBFS: Float = -55f
        const val NOISE_FLOOR_TAU_MS: Float = 2000f
        const val SPEECH_MARGIN_DB: Float = 8f
        const val MIN_LISTEN_TRIGGER_DBFS: Float = -46f
        const val HOLD_MS: Float = 150f

        const val BARGE_IN_MARGIN_DB: Float = 14f
        const val BARGE_IN_FLOOR_DBFS: Float = -32f
        const val BARGE_IN_MIN_HOLD_MS: Float = 80f
        const val BARGE_IN_COOLDOWN_MS: Float = 600f
    }
}
