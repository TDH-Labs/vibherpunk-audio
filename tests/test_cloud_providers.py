"""Test Vibherpunk Audio Pure Cloud Providers Mode.
Verifies that when CLOUD_PROVIDERS_ONLY=1 or HERMES_VOICE_MODE=cloud:
- STT builds OpenAISTTService
- TTS builds OpenAITTSService
- Lane LLM builds OpenRouter cloud tier directly
"""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hermes_voice as hv
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService


class TestCloudProvidersMode(unittest.TestCase):
    @patch.dict(os.environ, {
        "CLOUD_PROVIDERS_ONLY": "1",
        "HERMES_STT": "cloud",
        "HERMES_TTS_ENGINE": "cloud",
        "OPENAI_API_KEY": "sk-mock-test-key-never-live",
        "OPENROUTER_API_KEY": "sk-mock-openrouter-key",
    })
    def test_build_stt_cloud(self):
        with patch.object(hv, "CLOUD_PROVIDERS_ONLY", True):
            stt = hv.build_stt()
            self.assertIsInstance(stt, OpenAISTTService)

    @patch.dict(os.environ, {
        "CLOUD_PROVIDERS_ONLY": "1",
        "HERMES_STT": "cloud",
        "HERMES_TTS_ENGINE": "cloud",
        "OPENAI_API_KEY": "sk-mock-test-key-never-live",
        "OPENROUTER_API_KEY": "sk-mock-openrouter-key",
    })
    def test_build_tts_cloud(self):
        with patch.object(hv, "CLOUD_PROVIDERS_ONLY", True):
            tts = hv.build_tts()
            self.assertIsInstance(tts, OpenAITTSService)

    @patch.dict(os.environ, {
        "CLOUD_PROVIDERS_ONLY": "1",
        "LANE_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "sk-mock-openrouter-key",
    })
    def test_build_lane_tiers_cloud(self):
        with patch.object(hv, "CLOUD_PROVIDERS_ONLY", True):
            tiers = hv._build_lane_tiers("https://openrouter.ai/api/v1", "openai/gpt-4o-mini")
            self.assertEqual(len(tiers), 1)
            self.assertEqual(tiers[0].name, "openrouter_cloud")
            self.assertEqual(tiers[0].base_url, "https://openrouter.ai/api/v1")
            self.assertFalse(tiers[0].is_local)


if __name__ == "__main__":
    unittest.main()
