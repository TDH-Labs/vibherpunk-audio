package com.vibherpunk.wearable.wear.ui

import androidx.annotation.DrawableRes
import com.vibherpunk.wearable.wear.R
import com.vibherpunk.wearable.wear.audio.PlaybackLipSyncEngine.MouthFrame
import com.vibherpunk.wearable.wear.state.AvatarVisualState

/**
 * Maps live watch avatar state to full-image-swap drawable resources.
 *
 * Every state swaps a complete pre-rendered portrait frame so mouth motion and ear-perk
 * transitions never overlay cutouts on a static base image.
 */
object WatchAvatarFrames {
    val ALL_DRAWABLE_RES_IDS: IntArray = intArrayOf(
        R.drawable.vibherpunk_closed,
        R.drawable.vibherpunk_mid,
        R.drawable.vibherpunk_wide,
        R.drawable.vibherpunk_open,
        R.drawable.vibherpunk_ear_perk,
        R.drawable.vibherpunk_ambient,
    )

    @DrawableRes
    fun resolveDrawableRes(
        avatar: AvatarVisualState,
        isAmbient: Boolean,
    ): Int {
        if (isAmbient) return R.drawable.vibherpunk_ambient
        return when {
            avatar.isSpeaking -> when (avatar.mouthFrame) {
                MouthFrame.CLOSED -> R.drawable.vibherpunk_closed
                MouthFrame.MID -> R.drawable.vibherpunk_mid
                MouthFrame.WIDE -> R.drawable.vibherpunk_wide
                MouthFrame.OPEN -> R.drawable.vibherpunk_open
            }
            avatar.earPerk -> R.drawable.vibherpunk_ear_perk
            else -> R.drawable.vibherpunk_closed
        }
    }
}
