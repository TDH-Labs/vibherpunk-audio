package com.vibherpunk.wearable.wear

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.drawable.Drawable
import android.os.Build
import android.os.Bundle
import android.view.MotionEvent
import android.view.View
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.DrawableRes
import androidx.core.content.ContextCompat
import androidx.fragment.app.FragmentActivity
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.wear.ambient.AmbientModeSupport
import com.vibherpunk.wearable.wear.databinding.ActivityWatchMainBinding
import com.vibherpunk.wearable.wear.service.WatchVoiceService
import com.vibherpunk.wearable.wear.state.AvatarVisualState
import com.vibherpunk.wearable.wear.state.WatchConversationStateMachine.SessionPhase
import com.vibherpunk.wearable.wear.state.WatchConversationStateMachine.UiState
import com.vibherpunk.wearable.wear.state.WatchConversationStateMachine.WatchMicMode
import com.vibherpunk.wearable.wear.state.WatchSessionRepository
import com.vibherpunk.wearable.wear.ui.WatchAvatarFrames
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

class MainActivity : FragmentActivity(), AmbientModeSupport.AmbientCallbackProvider {
    private lateinit var binding: ActivityWatchMainBinding
    private lateinit var ambientController: AmbientModeSupport.AmbientController
    // Pre-decoded full-portrait frames keep 23.8 Hz swaps off the PNG decoder on the UI thread.
    private var avatarDrawables: Map<Int, Drawable> = emptyMap()
    private var lastRenderedAvatarResId: Int = 0

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { grants ->
        if (grants[Manifest.permission.RECORD_AUDIO] == true) {
            WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_START)
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityWatchMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        avatarDrawables = buildMap(WatchAvatarFrames.ALL_DRAWABLE_RES_IDS.size) {
            for (resId in WatchAvatarFrames.ALL_DRAWABLE_RES_IDS) {
                ContextCompat.getDrawable(this@MainActivity, resId)?.let { put(resId, it) }
            }
        }
        setAvatarResource(R.drawable.vibherpunk_closed)

        ambientController = AmbientModeSupport.attach(this)

        binding.avatarContainer.setOnClickListener {
            val ui = WatchSessionRepository.uiState.value
            if (!ui.sessionRunning) {
                ensurePermissionsAndStart()
            } else if (ui.phase == SessionPhase.SPEAKING) {
                WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_TAP_INTERRUPT)
            } else {
                WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_STOP)
            }
        }

        binding.modeButton.setOnClickListener {
            WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_TOGGLE_MIC_MODE)
        }

        binding.stopButton.setOnClickListener {
            WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_STOP)
        }

        binding.pttButton.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_PTT_START)
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_PTT_END)
                    true
                }
                else -> false
            }
        }

        binding.callApproveButton.setOnClickListener {
            val prompt = WatchSessionRepository.uiState.value.pendingCallPrompt ?: return@setOnClickListener
            WatchVoiceService.sendCallDecision(this, approve = true, prompt.requestId, prompt.nonce)
        }

        binding.callRejectButton.setOnClickListener {
            val prompt = WatchSessionRepository.uiState.value.pendingCallPrompt ?: return@setOnClickListener
            WatchVoiceService.sendCallDecision(this, approve = false, prompt.requestId, prompt.nonce)
        }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch {
                    WatchSessionRepository.uiState.collectLatest { renderUi(it) }
                }
                launch {
                    WatchSessionRepository.avatarState.collectLatest { renderAvatar(it) }
                }
            }
        }

        handleAutoStart(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleAutoStart(intent)
    }

    private fun handleAutoStart(intent: Intent?) {
        if (intent?.getBooleanExtra(EXTRA_AUTO_START, false) == true) {
            ensurePermissionsAndStart()
        }
    }

    private fun ensurePermissionsAndStart() {
        val needed = mutableListOf<String>()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            needed += Manifest.permission.RECORD_AUDIO
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            needed += Manifest.permission.POST_NOTIFICATIONS
        }
        if (needed.isEmpty()) {
            WatchVoiceService.sendAction(this, WatchVoiceService.ACTION_START)
        } else {
            permissionLauncher.launch(needed.toTypedArray())
        }
    }

    private fun renderUi(state: UiState) {
        if (state.isAmbient) {
            binding.modeButton.visibility = View.INVISIBLE
            binding.controlsRow.visibility = View.INVISIBLE
            binding.callOverlay.visibility = View.GONE
            binding.listeningHalo.setHaloIntensity(0f)
            setAvatarResource(R.drawable.vibherpunk_ambient)
            binding.statusText.text = if (state.sessionRunning) "Active" else "Ambient"
            return
        }

        binding.modeButton.visibility = View.VISIBLE
        binding.controlsRow.visibility = View.VISIBLE
        renderAvatar(WatchSessionRepository.avatarState.value)
        binding.modeButton.text = if (state.micMode == WatchMicMode.CONTINUOUS_BARGE_IN) {
            getString(R.string.mode_continuous)
        } else {
            getString(R.string.mode_half_duplex)
        }

        binding.stopButton.visibility = if (state.sessionRunning) View.VISIBLE else View.GONE
        binding.pttButton.visibility = if (
            state.sessionRunning && state.micMode == WatchMicMode.HALF_DUPLEX
        ) {
            View.VISIBLE
        } else {
            View.GONE
        }

        binding.statusText.text = when {
            !state.sessionRunning -> "Tap dog to talk"
            state.transcript.isNotBlank() -> state.transcript
            else -> "${state.phase.name.lowercase()} · ${state.transportStatus}"
        }

        val call = state.pendingCallPrompt
        if (call != null) {
            binding.callOverlay.visibility = View.VISIBLE
            val extTag = if (call.isExternal) " [EXT]" else ""
            binding.callRecipientText.text = "${call.recipientLabel}$extTag"
            binding.callPurposeText.text = call.purpose
        } else {
            binding.callOverlay.visibility = View.GONE
        }
    }

    private fun renderAvatar(avatar: AvatarVisualState) {
        val isAmbient = WatchSessionRepository.uiState.value.isAmbient
        binding.listeningHalo.setHaloIntensity(
            if (isAmbient || avatar.isSpeaking) 0f else avatar.haloIntensity,
        )
        setAvatarResource(WatchAvatarFrames.resolveDrawableRes(avatar, isAmbient))
    }

    private fun setAvatarResource(@DrawableRes resId: Int) {
        if (lastRenderedAvatarResId == resId) return
        lastRenderedAvatarResId = resId
        val cached = avatarDrawables[resId]
        if (cached != null) {
            binding.avatarImage.setImageDrawable(cached)
        } else {
            binding.avatarImage.setImageResource(resId)
        }
    }

    override fun getAmbientCallback(): AmbientModeSupport.AmbientCallback =
        object : AmbientModeSupport.AmbientCallback() {
            override fun onEnterAmbient(ambientDetails: Bundle?) {
                WatchSessionRepository.updateUi { it.copy(isAmbient = true) }
            }

            override fun onExitAmbient() {
                WatchSessionRepository.updateUi { it.copy(isAmbient = false) }
            }
        }

    companion object {
        const val EXTRA_AUTO_START = "extra_auto_start"
    }
}
