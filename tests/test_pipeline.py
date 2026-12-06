import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from pipeline import prepare, read_manifest

class PipelineTest(unittest.TestCase):
    def test_ingestion_and_permissions(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','sine=frequency=440:duration=2','-c:a','pcm_s16le',str(p/'test.wav')],check=True)
            item={'source_id':'test','path':'test.wav','rights_reference':'synthetic test only','stt_allowed':True,'tts_allowed':False}
            (p/'manifest.jsonl').write_text(json.dumps(item)+'\n'+json.dumps(dict(item,source_id='denied',stt_allowed=False))+'\n'+json.dumps(dict(item,source_id='duplicate'))+'\n')
            self.assertEqual(prepare(p/'manifest.jsonl',p/'out'),1)
            row=json.loads((p/'out/draft.jsonl').read_text())
            self.assertTrue((p/'out'/row['audio']).exists())
            self.assertEqual(row['text'],'')
            self.assertFalse(row['reviewed'])
            self.assertFalse(row['tts_allowed'])
            self.assertEqual(row['source_id'],'test')
    def test_reject_nonboolean(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'manifest.jsonl'
            p.write_text(json.dumps({'source_id':'test','path':'x','rights_reference':'test','stt_allowed':'false','tts_allowed':False}))
            with self.assertRaises(ValueError):
                list(read_manifest(p))

if __name__=='__main__':
    unittest.main()
