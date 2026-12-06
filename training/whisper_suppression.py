"""Opt-in, hash-pinned Whisper nonspeech suppression; never alter transcripts."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

POLICY_NAME = "whisper-standard-v1"
POLICY_FILE = Path(__file__).with_name("policies") / "whisper-standard-v1.json"
SOURCE_MODEL = "openai/whisper-base"
SOURCE_REVISION = "e37978b90ca9030d5170a5c07aadb050351a65bb"
SOURCE_FILE_SHA256 = "444b3f636d2fff89dd9ecf549e2a085b61f7ff0fa0246d4628bac6a3b8cc9ba4"
VOCABULARY_SHA256 = "4edec64036830aacae61d6691b5df2133b187e264344de2eb44bac3ab488c080"
TOKEN_SENTINELS = {28: "=", 6585: "Ġ=", 50257: "<|endoftext|>",
                   50258: "<|startoftranscript|>", 50276: "<|hi|>",
                   50359: "<|transcribe|>", 50363: "<|notimestamps|>"}


def load_standard_policy():
    data = POLICY_FILE.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCE_FILE_SHA256:
        raise ValueError("Pinned Whisper suppression policy file SHA256 differs")
    policy = json.loads(data)
    tokens = policy["suppress_tokens"]
    if len(tokens) != 88 or len(set(tokens)) != 88:
        raise ValueError("Expected the exact upstream 88-token suppression policy")
    return policy, digest


def assert_compatible_tokenizer(tokenizer, model_config):
    if model_config.model_type != "whisper" or model_config.vocab_size != 51865 or len(tokenizer) != 51865:
        raise ValueError("Standard policy requires the compatible multilingual Whisper vocabulary")
    for token_id, spelling in TOKEN_SENTINELS.items():
        if tokenizer.convert_ids_to_tokens(token_id) != spelling:
            raise ValueError(f"Whisper suppression token ID {token_id} has an incompatible spelling")
    vocabulary = tokenizer.get_vocab()
    digest = hashlib.sha256(json.dumps(vocabulary, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":")).encode()).hexdigest()
    if len(vocabulary) != 51865 or digest != VOCABULARY_SHA256:
        raise ValueError("Whisper tokenizer vocabulary mapping differs from the pinned policy source")
    return {"vocab_size": 51865, "tokenizer_vocabulary_sha256": digest,
            "token_id_sentinels_verified": True}


def apply_suppression_policy(generation, tokenizer, model_config, name="checkpoint"):
    """Change only suppress_tokens on the caller's evaluation configuration.

    The default does not inspect tokenizer compatibility or change any settings.
    begin_suppress_tokens and every other decoding setting remain unchanged.
    """
    before = copy.deepcopy(getattr(generation, "suppress_tokens", None))
    begin = copy.deepcopy(getattr(generation, "begin_suppress_tokens", None))
    receipt = {"name": name, "applied": False, "policy_file_sha256": None,
               "source_file_sha256": None, "checkpoint_suppress_tokens": before,
               "effective_suppress_tokens": before, "effective_begin_suppress_tokens": begin,
               "scope": "suppress_tokens only; begin_suppress_tokens and other settings unchanged"}
    if name == "checkpoint":
        return receipt
    if name != POLICY_NAME:
        raise ValueError(f"Unknown suppression policy: {name}")
    policy, digest = load_standard_policy()
    compatibility = assert_compatible_tokenizer(tokenizer, model_config)
    generation.suppress_tokens = list(policy["suppress_tokens"])
    receipt.update(applied=True, policy_file=str(POLICY_FILE), policy_file_sha256=digest,
                   source_model=SOURCE_MODEL, source_revision=SOURCE_REVISION,
                   source_url=f"https://huggingface.co/{SOURCE_MODEL}/resolve/{SOURCE_REVISION}/generation_config.json",
                   source_file_sha256=SOURCE_FILE_SHA256, compatibility=compatibility,
                   effective_suppress_tokens=list(generation.suppress_tokens))
    return receipt
