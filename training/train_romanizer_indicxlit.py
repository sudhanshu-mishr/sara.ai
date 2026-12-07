#!/usr/bin/env python3
"""Bounded CPU style fine-tuning of the trusted official IndicXlit I2R checkpoint.

This is a Hindi-word transliteration experiment, not audio/STT training. Legacy
Fairseq checkpoints use pickle: load only the hash-verified upstream release or
your own checkpoints. This program never downloads assets or sends telemetry.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import resource
import sys
import time
import unicodedata

import numpy as np
import torch
from torch.nn import functional as F
from fairseq import checkpoint_utils, options, tasks
from fairseq.data import data_utils
from fairseq.dataclass.utils import convert_namespace_to_omegaconf
from omegaconf import OmegaConf


UPSTREAM_SHA256 = "45ffecef88d990ae12f915939b91267a3fc8f69f26331baa59f7932005976f28"
CACHE_SUFFIXES = {"in_proj_weight", "in_proj_bias", "out_proj_weight", "out_proj_bias",
                  "fc1_weight", "fc1_bias", "fc2_weight", "fc2_bias"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def canonical(value: str) -> str:
    return unicodedata.normalize("NFC", value).strip()


def distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
        previous = current
    return previous[-1]


def load_rows(path: Path, split: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty {split} data: {path}")
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"Unexpected split for {row.get('id')}: {row.get('split')}")
        for field in ("id", "native", "roman", "group_id", "label_status"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Missing/non-string field {field}: {row}")
        if row["native"] != canonical(row["native"]) or row["roman"] != canonical(row["roman"]).lower():
            raise ValueError("Corpus must already have NFC native and lowercase canonical targets")
        if not row["roman"].isascii() or any(c.isspace() for c in row["native"] + row["roman"]):
            raise ValueError("This experiment accepts isolated native words and ASCII Roman targets")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {split}")
    return rows


def assert_disjoint(train: list[dict], holdout: list[dict]) -> None:
    for field in ("id", "native", "roman", "group_id"):
        if {r[field] for r in train} & {r[field] for r in holdout}:
            raise ValueError(f"Training/holdout overlap in {field}")
    without_nukta = lambda s: "".join(c for c in unicodedata.normalize("NFD", s) if c != "\u093c")
    if {without_nukta(r["native"]) for r in train} & {without_nukta(r["native"]) for r in holdout}:
        raise ValueError("Training/holdout overlap after nukta equivalence")


class WordModel:
    """Official Fairseq architecture/task with the published character-level input format."""
    def __init__(self, checkpoint: Path, data_dir: Path, lang_list: Path, beam: int, batch_size: int):
        parser = options.get_interactive_generation_parser()
        parser.set_defaults(path=str(checkpoint), task="translation_multi_simple_epoch",
                            beam=beam, nbest=1, cpu=True, batch_size=batch_size,
                            buffer_size=batch_size + 1)
        args = options.parse_args_and_arch(parser, input_args=[str(data_dir)])
        languages = lang_list.read_text().strip().splitlines()
        args.lang_pairs = ",".join(lang + "-en" for lang in languages if lang != "en")
        args.lang_dict = str(lang_list)
        self.cfg = convert_namespace_to_omegaconf(args)
        self.task = tasks.setup_task(self.cfg.task)
        # Read the trusted checkpoint separately to retain its original key set.
        # Fairseq augments this set with duplicate encoder inference caches.
        state = torch.load(checkpoint, map_location="cpu")
        self.original_keys = tuple(state["model"])
        self.template = {key: state[key] for key in ("args", "cfg", "task_state") if key in state}
        del state
        self.model = checkpoint_utils.load_model_ensemble([str(checkpoint)], task=self.task)[0][0]
        self.model.float().cpu()
        original = set(self.original_keys)
        self.cache_names = []
        for name, parameter in self.model.named_parameters():
            if name not in original:
                if not name.startswith("encoder.layers.") or name.rsplit(".", 1)[-1] not in CACHE_SUFFIXES:
                    raise ValueError(f"Unexpected parameter absent from upstream checkpoint: {name}")
                parameter.requires_grad_(False)
                self.cache_names.append(name)
        # Pre-norm IndicXlit already makes this fast path ineligible in Fairseq
        # 0.12.2. Pin the guard explicitly so pre/post decoding uses learned
        # projections and never a stale duplicate cache after optimizer updates.
        for layer in self.model.encoder.layers:
            layer.can_use_fastpath = False
        self.src = self.task.source_dictionary
        self.tgt = self.task.target_dictionary
        self.generator = self.task.build_generator([self.model], self.cfg.generation)
        self.batch_size = batch_size

    def source(self, word: str) -> torch.Tensor:
        if not word or any(c.isspace() for c in word):
            raise ValueError("Pass one nonempty native word per --word")
        return self.src.encode_line("__hi__ " + " ".join(canonical(word)), add_if_not_exist=False).long()

    def target(self, roman: str) -> torch.Tensor:
        return self.tgt.encode_line(" ".join(roman), add_if_not_exist=False).long()

    def tokens(self, rows: list[dict]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        encoded = []
        for row in rows:
            source, target = self.source(row["native"]), self.target(row["roman"])
            if (source == self.src.unk()).any() or (target == self.tgt.unk()).any():
                raise ValueError(f"Unknown source/target token in {row['id']} ({row['native']})")
            if len(source) > 1024 or len(target) > 1024:
                raise ValueError("An example exceeds the official model context; no truncation permitted")
            encoded.append((source, target))
        return encoded

    def batch(self, examples: list[tuple[torch.Tensor, torch.Tensor]]) -> dict:
        sources, targets = zip(*examples)
        return {
            "src_tokens": data_utils.collate_tokens(sources, self.src.pad(), self.src.eos(), left_pad=True),
            "src_lengths": torch.tensor([len(s) for s in sources], dtype=torch.long),
            "prev_output_tokens": data_utils.collate_tokens(targets, self.tgt.pad(), self.tgt.eos(),
                                                             left_pad=False, move_eos_to_beginning=True),
            "target": data_utils.collate_tokens(targets, self.tgt.pad(), self.tgt.eos(), left_pad=False),
        }

    def predict(self, words: list[str]) -> list[dict]:
        self.model.eval()
        results = []
        with torch.no_grad():
            for offset in range(0, len(words), self.batch_size):
                batch_words = words[offset:offset + self.batch_size]
                sources = [self.source(w) for w in batch_words]
                if any((s == self.src.unk()).any().item() for s in sources):
                    raise ValueError("Prediction input contains a source token outside the model dictionary")
                sample = {"net_input": {
                    "src_tokens": data_utils.collate_tokens(sources, self.src.pad(), self.src.eos(), left_pad=True),
                    "src_lengths": torch.tensor([len(s) for s in sources], dtype=torch.long),
                }}
                hypotheses = self.task.inference_step(self.generator, [self.model], sample)
                for word, hypos in zip(batch_words, hypotheses):
                    top = hypos[0]
                    text = "".join(self.tgt.string(top["tokens"].cpu()).split())
                    results.append({"native": word, "prediction": text,
                                    "decoder_score_natural_log": float(top["score"]),
                                    "ended_with_eos": int(top["tokens"][-1]) == self.tgt.eos()})
        return results

    def clean_state(self) -> dict:
        state = self.model.state_dict()
        return {key: state[key].detach().cpu().clone() for key in self.original_keys}


def model_digest(state: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def evaluate(model: WordModel, rows: list[dict], output: Path, prefix: str, protocol_sha: str) -> dict:
    started = time.perf_counter()
    predictions = model.predict([row["native"] for row in rows])
    enriched = []
    for row, prediction in zip(rows, predictions):
        target, hypothesis = row["roman"], canonical(prediction["prediction"]).lower()
        enriched.append({**row, **prediction, "preferred_target": target,
                         "exact_preferred_spelling": target == hypothesis,
                         "character_edits": distance(target, hypothesis),
                         "protocol_sha256": protocol_sha})
    with (output / (prefix + "_predictions.jsonl")).open("w") as stream:
        for row in enriched:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    metrics = {
        "scope": "Agreement with one assistant-reviewed preferred Roman spelling per native word; not STT accuracy",
        "count": len(rows), "exact_matches": sum(r["exact_preferred_spelling"] for r in enriched),
        "word_exact_match_percent": 100 * sum(r["exact_preferred_spelling"] for r in enriched) / len(rows),
        "character_edits": sum(r["character_edits"] for r in enriched),
        "target_characters": sum(len(r["roman"]) for r in rows),
        "character_error_rate_percent": 100 * sum(r["character_edits"] for r in enriched) / sum(len(r["roman"]) for r in rows),
        "all_terminated_with_eos": all(r["ended_with_eos"] for r in enriched),
        "wall_seconds": time.perf_counter() - started, "protocol_sha256": protocol_sha,
        "limitations": ["Alternative valid spellings can be counted as errors.",
                        "Adaptation holdout disjointness does not prove absence from upstream pretraining."]}
    write_json(output / (prefix + "_metrics.json"), metrics)
    return metrics


def package_versions() -> dict:
    return {name: importlib.metadata.version(name) for name in
            ("torch", "torchaudio", "fairseq", "numpy", "hydra-core", "omegaconf")}


def train(args) -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.resume is None and (output / "protocol.json").exists():
        raise ValueError("Existing run directory: use --resume or a fresh output directory")
    if sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Trusted base checkpoint SHA256 mismatch")
    train_rows, holdout_rows = load_rows(args.train, "train"), load_rows(args.holdout, "holdout")
    assert_disjoint(train_rows, holdout_rows)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    model = WordModel(args.checkpoint, args.data_dir, args.lang_list, args.beam, args.batch_size)
    train_tokens = model.tokens(train_rows)
    model.tokens(holdout_rows)  # check only; never feed held-out labels into the optimizer
    initial_state = model.clean_state()
    initial_digest = model_digest(initial_state)
    protocol = {
        "schema": "sara.indicxlit_word_style_experiment.v1",
        "seed": args.seed, "max_steps": args.max_steps, "optimizer_wall_budget_seconds": args.max_train_seconds,
        "batch_size": args.batch_size, "gradient_accumulation": 1,
        "optimizer": {"name": "Adam", "learning_rate": args.learning_rate, "betas": [0.9, 0.98],
                      "eps": 1e-8, "weight_decay": 0, "schedule": "constant", "gradient_clip_l2": 1.0},
        "loss": "Mean cross entropy over non-padding target characters including EOS; no label smoothing",
        "precision": "float32", "device": "cpu", "cpu_threads": args.cpu_threads,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": args.checkpoint_sha256,
        "data_dir": str(args.data_dir.resolve()), "lang_list": str(args.lang_list.resolve()),
        "dictionary_files_sha256": {p.name: sha256(p) for p in sorted(args.data_dir.glob("dict.*.txt"))},
        "lang_list_sha256": sha256(args.lang_list),
        "train_sha256": sha256(args.train), "holdout_sha256": sha256(args.holdout),
        "train_rows": len(train_rows), "holdout_rows": len(holdout_rows),
        "trainable_original_parameters": sum(p.numel() for p in model.model.parameters() if p.requires_grad),
        "module_parameters_including_duplicate_caches": sum(p.numel() for p in model.model.parameters()),
        "frozen_framework_cache_parameters": model.cache_names,
        "fast_path": "Disabled consistently; official pre-norm architecture already makes the encoder fast path ineligible",
        "original_checkpoint_parameter_digest": initial_digest,
        "architecture": OmegaConf.to_container(OmegaConf.structured(model.model.cfg), resolve=True, enum_to_str=True),
        "original_dropout_preserved": float(model.model.cfg.dropout),
        "decoder": OmegaConf.to_container(model.cfg.generation, resolve=True, enum_to_str=True),
        "source_encoding": "NFC Unicode characters separated by spaces; __hi__ prefix; source EOS; source left padding",
        "target_encoding": "Lowercase ASCII characters; EOS; target right padding; decoder starts with EOS",
        "unknown_source_tokens": 0, "unknown_target_tokens": 0,
        "packages": package_versions(), "python": sys.version,
        "training_script_sha256": sha256(Path(__file__)),
        "selection": "One fixed run. Base and final only on all train/holdout words. No checkpoint/hyperparameter selection.",
        "independent_sentence_evaluation_read": False, "audio_or_stt_training": False,
    }
    if args.resume:
        saved_protocol = json.loads((output / "protocol.json").read_text())
        if protocol != saved_protocol:
            raise ValueError("Resume protocol differs from the frozen run configuration/data/code")
    else:
        write_json(output / "protocol.json", protocol)
    protocol_sha = sha256(output / "protocol.json")
    optimizer = torch.optim.Adam([p for p in model.model.parameters() if p.requires_grad],
                                 lr=args.learning_rate, betas=(0.9, 0.98), eps=1e-8, weight_decay=0)
    order_rng = torch.Generator().manual_seed(args.seed)
    order, cursor, completed, training_seconds = [], 0, 0, 0.0
    usage = Counter()
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu")
        if saved["protocol_sha256"] != protocol_sha:
            raise ValueError("Resume checkpoint protocol mismatch")
        if set(saved["model"]) != set(model.original_keys):
            raise ValueError("Resume learned-weight keys differ from the official architecture")
        # Fairseq rebuilds encoder caches in _load_from_state_dict. Supplying
        # the full validated key set also makes strictness explicit here.
        resume_state = model.model.state_dict()
        resume_state.update(saved["model"])
        model.model.load_state_dict(resume_state, strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        order_rng.set_state(saved["order_rng"])
        order, cursor, completed = saved["order"], saved["cursor"], saved["completed_steps"]
        usage.update(saved["training_row_usage"])
        training_seconds = saved["optimizer_seconds"]
        existing_log = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines() if line.strip()]
        if existing_log and existing_log[-1]["step"] > completed:
            raise ValueError("Checkpoint rollback would collide with later logged steps; use a fresh output copy")
    else:
        evaluate(model, train_rows, output, "base_train", protocol_sha)
        evaluate(model, holdout_rows, output, "base_holdout", protocol_sha)
        # Baseline inference must not change the training RNG trajectory.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    model.model.train()

    def save_resume() -> Path:
        checkpoint = output / "checkpoint_latest.pt"
        temporary = output / "checkpoint_latest.pt.tmp"
        torch.save({"schema": "sara.indicxlit_resume.v1", "protocol_sha256": protocol_sha,
                    "model": model.clean_state(), "optimizer": optimizer.state_dict(),
                    "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(), "order_rng": order_rng.get_state(),
                    "order": order, "cursor": cursor, "completed_steps": completed,
                    "training_row_usage": dict(usage), "optimizer_seconds": training_seconds}, temporary)
        temporary.replace(checkpoint)
        return checkpoint

    started = time.perf_counter()
    previous_training_seconds = training_seconds
    with (output / "steps.jsonl").open("a") as log:
        while completed < args.max_steps:
            training_seconds = previous_training_seconds + time.perf_counter() - started
            if training_seconds >= args.max_train_seconds:
                break
            indexes = []
            while len(indexes) < args.batch_size:
                if cursor >= len(order):
                    order = torch.randperm(len(train_rows), generator=order_rng).tolist()
                    cursor = 0
                indexes.append(order[cursor])
                cursor += 1
            batch = model.batch([train_tokens[index] for index in indexes])
            target = batch.pop("target")
            optimizer.zero_grad(set_to_none=True)
            logits = model.model(**batch)[0]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                   ignore_index=model.tgt.pad(), reduction="mean")
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; stopping without changing hyperparameters")
            loss.backward()
            gradients = [p.grad for p in model.model.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
                raise FloatingPointError("Missing or nonfinite gradients")
            nonzero = sum(bool(torch.count_nonzero(g).item()) for g in gradients)
            norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.model.parameters() if p.requires_grad], 1.0))
            if nonzero == 0 or not math.isfinite(norm) or norm <= 0:
                raise FloatingPointError("Zero/invalid gradient norm")
            optimizer.step()
            completed += 1
            for index in indexes:
                usage[train_rows[index]["id"]] += 1
            training_seconds = previous_training_seconds + time.perf_counter() - started
            record = {"step": completed, "loss": float(loss.detach()), "gradient_norm_before_clip": norm,
                      "nonzero_gradient_tensors": nonzero, "gradient_tensors": len(gradients),
                      "learning_rate": optimizer.param_groups[0]["lr"], "seen_unique_train_rows": len(usage),
                      "examples_processed": sum(usage.values()), "optimizer_seconds": training_seconds}
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
            if completed == 1 or completed % 10 == 0:
                print(json.dumps(record), flush=True)
            if completed % 50 == 0:
                save_resume()
    latest = save_resume()
    final_state = model.clean_state()
    delta_squared = sum(float((final_state[k].double() - initial_state[k].double()).square().sum())
                        for k in initial_state if initial_state[k].is_floating_point())
    changed_tensors = sum(not torch.equal(initial_state[k], final_state[k]) for k in initial_state)
    summary = {"completed_steps": completed, "requested_steps": args.max_steps,
               "completed_fixed_run": completed == args.max_steps, "optimizer_seconds": training_seconds,
               "examples_processed": sum(usage.values()), "seen_unique_train_rows": len(usage),
               "expected_train_rows": len(train_rows), "all_train_rows_used": len(usage) == len(train_rows),
               "training_row_usage": dict(usage), "initial_parameter_digest": initial_digest,
               "final_parameter_digest": model_digest(final_state), "changed_state_tensors": changed_tensors,
               "parameter_delta_l2": math.sqrt(delta_squared), "protocol_sha256": protocol_sha,
               "resume_checkpoint": latest.name, "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "recognition_quality_claimed": False, "independent_sentence_evaluation_read": False}
    if completed == args.max_steps:
        if not changed_tensors or not delta_squared or len(usage) != len(train_rows):
            raise RuntimeError("Training proof/data coverage checks failed")
        summary["final_train"] = evaluate(model, train_rows, output, "final_train", protocol_sha)
        summary["final_holdout"] = evaluate(model, holdout_rows, output, "final_holdout", protocol_sha)
        exported = {**model.template, "model": final_state,
                    "optimizer_history": [{"criterion_name": "CrossEntropyCriterion", "optimizer_name": "Adam",
                                           "lr_scheduler_state": {}, "num_updates": completed}],
                    "last_optimizer_state": None, "extra_state": {"sara_protocol_sha256": protocol_sha}}
        export_path = output / "indicxlit_roman_style_final.pt"
        torch.save(exported, export_path)
        summary["inference_export"] = {"file": export_path.name, "sha256": sha256(export_path),
                                       "bytes": export_path.stat().st_size, "optimizer_tensors_included": False}
    else:
        summary["stop_reason"] = "Fixed wall-time budget reached; no completed-model export or final score claimed"
    write_json(output / "training_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("train", "predict", "format"):
        sub = commands.add_parser(name)
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument("--data-dir", type=Path, required=True, help="Official corpus-bin directory")
        sub.add_argument("--lang-list", type=Path, required=True)
        sub.add_argument("--cpu-threads", type=int, default=8)
        sub.add_argument("--beam", type=int, default=4)
        sub.add_argument("--batch-size", type=int, default=16)
        if name == "train":
            sub.add_argument("--train", type=Path, required=True)
            sub.add_argument("--holdout", type=Path, required=True)
            sub.add_argument("--output-dir", type=Path, required=True)
            sub.add_argument("--checkpoint-sha256", default=UPSTREAM_SHA256)
            sub.add_argument("--max-steps", type=int, default=100)
            sub.add_argument("--learning-rate", type=float, default=2e-5)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--max-train-seconds", type=float, default=480)
            sub.add_argument("--resume", type=Path)
        elif name == "predict":
            sub.add_argument("--word", action="append", required=True)
            sub.add_argument("--output", type=Path)
        else:
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--text")
            source.add_argument("--input", type=Path)
            sub.add_argument("--output", type=Path, help="UTF-8 formatted text; existing input is never overwritten")
            sub.add_argument("--metadata", type=Path, help="Optional separate JSON with model fallback predictions")
    return cli


def main() -> None:
    args = parser().parse_args()
    if min(args.cpu_threads, args.beam, args.batch_size) < 1:
        raise ValueError("Thread count, beam and batch size must be positive")
    if args.command == "train":
        if args.max_steps < 1 or args.learning_rate <= 0 or args.max_train_seconds <= 0:
            raise ValueError("Training steps, LR and wall-time budget must be positive")
        train(args)
    elif args.command == "predict":
        torch.set_num_threads(args.cpu_threads)
        started = time.perf_counter()
        model = WordModel(args.checkpoint, args.data_dir, args.lang_list, args.beam, args.batch_size)
        result = {"predictions": model.predict(args.word), "checkpoint_sha256": sha256(args.checkpoint),
                  "beam": args.beam, "wall_seconds": time.perf_counter() - started,
                  "word_transliteration_only": True}
        if args.output:
            write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    else:
        if args.input and args.output and args.input.resolve() == args.output.resolve():
            raise ValueError("Choose an output path distinct from the input")
        if args.metadata and ((args.input and args.metadata.resolve() == args.input.resolve()) or
                              (args.output and args.metadata.resolve() == args.output.resolve())):
            raise ValueError("Metadata must be separate from input/output text")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from stt.romanize import romanize_text
        text = args.text if args.text is not None else args.input.read_bytes().decode("utf-8")
        torch.set_num_threads(args.cpu_threads)
        model = WordModel(args.checkpoint, args.data_dir, args.lang_list, args.beam, args.batch_size)
        cache = {}

        def word_fallback(native: str) -> str:
            if native not in cache:
                cache[native] = model.predict([native])[0]
            return cache[native]["prediction"]

        formatted = romanize_text(text, word_fallback=word_fallback)
        if args.output:
            args.output.write_bytes(formatted.encode("utf-8"))
        if args.metadata:
            write_json(args.metadata, {"checkpoint_sha256": sha256(args.checkpoint), "beam": args.beam,
                                      "model_fallback_words": list(cache.values()),
                                      "scope": "Existing phrase/word preferences plus neural fallback for unknown native words; no ASR correction"})
        sys.stdout.buffer.write(formatted.encode("utf-8"))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
