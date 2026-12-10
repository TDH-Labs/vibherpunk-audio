package com.vibherpunk.wearable.wear.state

import com.vibherpunk.wearable.wear.audio.PlaybackLipSyncEngine
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

data class AvatarVisualState(
    val mouthFrame: PlaybackLipSyncEngine.MouthFrame = PlaybackLipSyncEngine.MouthFrame.CLOSED,
    val earPerk: Boolean = false,
    val haloIntensity: Float = 0f,
    val isSpeaking: Boolean = false,
)

object WatchSessionRepository {
    private val _uiState = MutableStateFlow(WatchConversationStateMachine.UiState())
    val uiState: StateFlow<WatchConversationStateMachine.UiState> = _uiState.asStateFlow()

    private val _avatarState = MutableStateFlow(AvatarVisualState())
    val avatarState: StateFlow<AvatarVisualState> = _avatarState.asStateFlow()

    fun updateUi(transform: (WatchConversationStateMachine.UiState) -> WatchConversationStateMachine.UiState) {
        _uiState.update(transform)
    }

    fun updateAvatar(state: AvatarVisualState) {
        _avatarState.value = state
    }

    fun reset() {
        _uiState.value = WatchConversationStateMachine.UiState()
        _avatarState.value = AvatarVisualState()
    }
}
