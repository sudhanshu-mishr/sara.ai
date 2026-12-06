import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from data_engine import register, rows, transcribe, report, script_hint, write_rows


class DataEngineTest(unittest.TestCase):
    def test_register_and_gate(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p/'source.mp3').write_bytes(b'test bytes')
            item = dict(source_id='yes',local_path='source.mp3',rights_reference='test only',
                        stt_allowed=True,tts_allowed=False)
            write_rows(p/'sources.jsonl',[item,dict(item,source_id='no',stt_allowed=False)])
            result = list(rows(register(p/'sources.jsonl',p/'work')))
            self.assertEqual(len(result),1)
            self.assertEqual((p/'work'/result[0]['path']).read_bytes(),b'test bytes')
            self.assertFalse(result[0]['tts_allowed'])

    def test_direct_url_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            write_rows(p/'sources.jsonl',[dict(source_id='a',direct_url='https://example.org/a.mp3',
                       rights_reference='test',stt_allowed=True,tts_allowed=False)])
            with self.assertRaisesRegex(ValueError,'--download'):
                register(p/'sources.jsonl',p/'work')

    def test_mock_transcription(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p/'a.wav').touch()
            write_rows(p/'draft.jsonl',[dict(audio='a.wav',source_id='x',start_s=0,end_s=4)])
            class FakeModel:
                def transcribe(self,*args,**kwargs):
                    return iter([SimpleNamespace(text='भाई meeting कब है',avg_logprob=-0.4,
                                  no_speech_prob=0.01,compression_ratio=1.1)]), SimpleNamespace(
                                  language='hi',language_probability=0.9)
            labels = transcribe(p/'draft.jsonl',p/'labels.jsonl',FakeModel())
            self.assertEqual(labels[0]['script_hint'],'mixed-script')
            self.assertFalse(labels[0]['reviewed'])
            self.assertEqual(report(labels)['nonempty_transcripts'],1)
            self.assertEqual(script_hint('bhai meeting kab hai'),'latin')

if __name__ == '__main__':
    unittest.main()
