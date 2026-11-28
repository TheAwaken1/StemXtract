from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

import stemxtract


class SeparationAudioTests(unittest.TestCase):
    def test_mono_input_reaches_demucs_without_torchaudio_decoding_apis(self):
        audio_api = SimpleNamespace(functional=stemxtract.torchaudio.functional)
        input_rate = 24000
        expected_rate = stemxtract.SAMPLE_RATE
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "mono.wav"
            stemxtract.sf.write(path, stemxtract.np.zeros(input_rate), input_rate)
            with (
                patch.object(stemxtract, "torchaudio", audio_api),
                patch.object(stemxtract.torch.cuda, "is_available", return_value=False),
                patch.object(stemxtract.platform, "system", return_value="Windows"),
                patch.object(stemxtract.pretrained, "get_model"),
                patch.object(stemxtract.apply, "apply_model",
                             return_value=stemxtract.torch.zeros(1, 4, 2, expected_rate)) as separate,
            ):
                result = stemxtract.process_audio(
                    str(path), "isolate_vocals", "htdemucs", stem_only="vocals",
                )

        self.assertIsNone(result["error"])
        self.assertEqual(separate.call_args.args[1].shape, (1, 2, expected_rate))
        audio, rate = result["selected_stem"]
        self.assertEqual(audio.shape, (expected_rate, 2))
        self.assertEqual(rate, expected_rate)
