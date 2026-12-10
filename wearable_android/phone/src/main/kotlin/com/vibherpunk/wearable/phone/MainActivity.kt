package com.vibherpunk.wearable.phone

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.vibherpunk.wearable.phone.databinding.ActivityMainBinding
import com.vibherpunk.wearable.phone.loopback.LoopbackTestRunner
import com.vibherpunk.wearable.phone.net.BridgeWebSocketClient
import com.vibherpunk.wearable.phone.service.RelayForegroundService
import com.vibherpunk.wearable.phone.service.RelayStateRepository
import com.vibherpunk.wearable.phone.storage.KeystoreTokenStore
import com.vibherpunk.wearable.phone.storage.RelayConfig
import com.vibherpunk.wearable.phone.transport.EndpointTransport
import com.vibherpunk.wearable.protocol.PairingCodec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var tokenStore: KeystoreTokenStore

    private val notificationPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { _ -> }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        tokenStore = KeystoreTokenStore(this)
        loadConfigIntoInputs(tokenStore.load())
        handleIncomingPairingIntent(intent)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED
            ) {
                notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }

        binding.btnSaveConfig.setOnClickListener {
            val updated = readConfigFromInputs()
            tokenStore.save(updated)
            Toast.makeText(this, "Saved encrypted config in Android Keystore", Toast.LENGTH_SHORT).show()
        }

        binding.btnApplyPairing.setOnClickListener {
            val raw = binding.inputPairing.text?.toString().orEmpty()
            applyPairingInput(raw)
        }

        binding.btnToggleRelay.setOnClickListener {
            val isRunning = RelayStateRepository.state.value.relayRunning
            if (isRunning) {
                RelayForegroundService.stop(this)
            } else {
                val cfg = readConfigFromInputs()
                tokenStore.save(cfg)
                if (!cfg.isPaired) {
                    Toast.makeText(this, "Pair or enter token + device ID first", Toast.LENGTH_SHORT).show()
                    return@setOnClickListener
                }
                RelayForegroundService.start(this)
            }
        }

        binding.btnLoopbackTest.setOnClickListener {
            val cfg = readConfigFromInputs()
            tokenStore.save(cfg)
            binding.btnLoopbackTest.isEnabled = false
            binding.txtLoopbackResult.text = "Running Bridge Loopback Test..."
            lifecycleScope.launch {
                val runner = LoopbackTestRunner(applicationContext, lifecycleScope)
                val res = runner.run(cfg, playAudio = true)
                binding.btnLoopbackTest.isEnabled = true
                binding.txtLoopbackResult.text = if (res.success) {
                    "PASS (${res.roundTripMs} ms)\n" +
                        "Session: ${res.sessionId}\n" +
                        "Up: ${res.uplinkFrames} frames, Down: ${res.downlinkFrames} frames (${res.decodedSamples} samples)\n" +
                        "You: ${res.userTranscript}\n" +
                        "Reply: ${res.assistantText}"
                } else {
                    "FAIL (${res.roundTripMs} ms): ${res.error ?: "No audio returned"}"
                }
            }
        }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                RelayStateRepository.state.collectLatest { st ->
                    binding.btnToggleRelay.text = if (st.relayRunning) {
                        getString(R.string.stop_relay)
                    } else {
                        getString(R.string.start_relay)
                    }
                    binding.txtRelayStatus.text = buildString {
                        appendLine("Relay: ${if (st.relayRunning) "RUNNING (connectedDevice FGS)" else "STOPPED (zero idle service)"}")
                        appendLine("WakeLock: ${if (st.wakeLockHeld) "HELD (locked-screen safe)" else "released"}")
                        appendLine("Bridge WSS: ${formatBridgeState(st.bridgeState)}")
                        appendLine("Endpoint: ${formatTransportState(st.transportState)}")
                        appendLine("Session: ${st.sessionId ?: "-"}")
                        append("Packets: up=${st.uplinkPackets} down=${st.downlinkPackets}")
                        if (!st.lastError.isNullOrBlank()) {
                            appendLine()
                            append("Error: ${st.lastError}")
                        }
                    }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIncomingPairingIntent(intent)
    }

    private fun handleIncomingPairingIntent(intent: Intent?) {
        val data = intent?.data ?: return
        if (data.scheme == "vibherpunk" && data.host == "pair") {
            binding.inputPairing.setText(data.toString())
            applyPairingInput(data.toString())
        }
    }

    private fun applyPairingInput(raw: String) {
        runCatching { PairingCodec.parse(raw) }
            .onSuccess { parsed ->
                when (parsed) {
                    is PairingCodec.ParsedInput.Direct -> {
                        val cfg = readConfigFromInputs().copy(
                            wssUrl = parsed.payload.wssUrl,
                            token = parsed.payload.token,
                            deviceId = parsed.payload.deviceId,
                            userId = parsed.payload.userId,
                        )
                        tokenStore.save(cfg)
                        loadConfigIntoInputs(cfg)
                        Toast.makeText(this, "Paired and saved to Keystore", Toast.LENGTH_SHORT).show()
                    }
                    is PairingCodec.ParsedInput.OneTimeCode -> {
                        exchangeSixDigitCode(parsed.sixDigits)
                    }
                }
            }
            .onFailure { err ->
                Toast.makeText(this, "Pairing parse error: ${err.message}", Toast.LENGTH_LONG).show()
            }
    }

    private fun exchangeSixDigitCode(code: String) {
        val cfg = readConfigFromInputs()
        val pairHttpUrl = cfg.wssUrl
            .replaceFirst("wss://", "https://")
            .replaceFirst("ws://", "http://")
            .replace(Regex("/ws$"), "/pair")
        binding.txtLoopbackResult.text = "Exchanging 6-digit pairing code..."
        lifecycleScope.launch(Dispatchers.IO) {
            val result = runCatching {
                val client = OkHttpClient()
                val bodyJson = """{"code":"$code","device_id":"${cfg.deviceId}"}"""
                val req = Request.Builder()
                    .url(pairHttpUrl)
                    .post(bodyJson.toRequestBody("application/json".toMediaType()))
                    .build()
                client.newCall(req).execute().use { resp ->
                    val raw = resp.body?.string().orEmpty()
                    if (!resp.isSuccessful) {
                        error("HTTP ${resp.code}: $raw")
                    }
                    val obj = Json.parseToJsonElement(raw).jsonObject
                    cfg.copy(
                        token = obj["token"]?.jsonPrimitive?.content ?: error("Missing token"),
                        deviceId = obj["device_id"]?.jsonPrimitive?.content ?: cfg.deviceId,
                        wssUrl = obj["wss_url"]?.jsonPrimitive?.content ?: cfg.wssUrl,
                    )
                }
            }
            withContext(Dispatchers.Main) {
                result.onSuccess { updated ->
                    tokenStore.save(updated)
                    loadConfigIntoInputs(updated)
                    binding.txtLoopbackResult.text = "Paired via 6-digit code."
                }.onFailure { err ->
                    binding.txtLoopbackResult.text = "6-digit code exchange failed: ${err.message}"
                }
            }
        }
    }

    private fun loadConfigIntoInputs(cfg: RelayConfig) {
        binding.inputWssUrl.setText(cfg.wssUrl)
        binding.inputDeviceId.setText(cfg.deviceId)
        binding.inputToken.setText(cfg.token)
    }

    private fun readConfigFromInputs(): RelayConfig {
        val existing = tokenStore.load()
        return existing.copy(
            wssUrl = binding.inputWssUrl.text?.toString()?.trim().orEmpty()
                .ifEmpty { RelayConfig.DEFAULT_WSS_URL },
            deviceId = binding.inputDeviceId.text?.toString()?.trim().orEmpty()
                .ifEmpty { "graphene-phone-1" },
            token = binding.inputToken.text?.toString()?.trim().orEmpty(),
        )
    }

    private fun formatBridgeState(state: BridgeWebSocketClient.ConnectionState): String = when (state) {
        BridgeWebSocketClient.ConnectionState.Disconnected -> "Disconnected"
        BridgeWebSocketClient.ConnectionState.Connecting -> "Connecting..."
        is BridgeWebSocketClient.ConnectionState.Connected ->
            "Connected (session=${state.sessionId ?: "?"}, resumed=${state.resumed})"
        is BridgeWebSocketClient.ConnectionState.Reconnecting ->
            "Reconnecting #${state.attempt} in ${state.nextDelayMs}ms (${state.reason})"
        is BridgeWebSocketClient.ConnectionState.Failed -> "Failed (${state.reason})"
    }

    private fun formatTransportState(state: EndpointTransport.TransportState): String = when (state) {
        EndpointTransport.TransportState.Idle -> "Idle"
        is EndpointTransport.TransportState.Connecting -> "Connecting (${state.detail})"
        is EndpointTransport.TransportState.Connected -> "Connected (${state.endpointName})"
        is EndpointTransport.TransportState.Blocked -> "Blocked (${state.reason})"
        is EndpointTransport.TransportState.Error -> "Error (${state.message})"
    }
}
