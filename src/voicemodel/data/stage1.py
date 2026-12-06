"""Build the stage 1 training set and publish it to Hugging Face, one shard at a time.

    export HF_TOKEN=hf_...                       # write access
    python -m voicemodel.data.stage1 --sources ivr_hi mucs_hinglish --repo sauravssss/voice-model-stage1
    python -m voicemodel.data.stage1 --list      # the sources and what they add

Each source shard is downloaded, cleaned exactly like stage 0 (24 kHz mono,
silence trimmed, peak normalised, the same quality checks as
``voicemodel.data.prepare``), written as parquet with FLAC audio, uploaded and
deleted. Disk use stays at a few source shards however large the corpus. The
output has the same columns as the starter set, so ``voicemodel.data.from_hub``
reads it unchanged. Run it again to resume: shards already in the repository are
skipped.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from .prepare import clean_audio, reject_reason, split_of


@dataclass
class Source:
    repo: str
    lang: str                      # "hi", "en" or "hinglish"
    licence: str
    text: str                      # column holding the transcript
    speaker: str | None = None     # column holding a speaker id; None means `fixed_speaker`
    fixed_speaker: str | None = None
    speaker_from_path: bool = False  # speaker is the file name up to its last underscore
    unnamed_speaker: str | None = None  # with speaker_from_path: speaker of files whose name has none
    gender: str | None = None      # column holding the gender, if any
    files: str = "data/train-*.parquet"
    keep: dict = field(default_factory=dict)   # column -> substring a row must contain
    note: str = ""


SOURCES: dict[str, Source] = {
    "ivr_hi": Source("SPRINGLab/IndicVoices-R_Hindi", "hi", "CC BY 4.0 (IndicVoices-R, AI4Bharat)", "text",
                     speaker="speaker_id", gender="gender",
                     note="Hundreds of Hindi speakers from many districts, restored crowd speech"),
    "mucs_hinglish": Source("dianavdavidson/MUCS-Hinglish", "hinglish", "CC BY-SA 4.0 (OpenSLR 104, MUCS 2021)",
                            "transcript", speaker="speaker_id",
                            note="Real Hindi-English code-mixed narration, 250+ speakers, 16 kHz"),
    "syspin_hi_male": Source("SayantanJoker/SYSPIN_Hindi_Male_TTS", "hi", "CC BY 4.0 (SYSPIN, IISc)",
                             "transcription", fixed_speaker="syspin_hi_male", note="Studio Hindi male voice"),
    "syspin_hi_female": Source("nikk13/iisc_syspin_tts_hindi-female", "hi", "CC BY 4.0 (SYSPIN, IISc)",
                               "sentence", fixed_speaker="syspin_hi_female", files="data/*.parquet",
                               note="Studio Hindi female voice"),
    "indictts_en": Source("SPRINGLab/IndicTTS-English", "en", "IndicTTS (IIT Madras)", "text",
                          speaker_from_path=True,
                          # Odia male's files are named arctic_a0001, c0001 ... with no speaker; they sit
                          # between Odia female and Rajasthani female, and Odia male is otherwise missing.
                          unnamed_speaker="train_odiamale", note="Indian English from speakers of many regional languages"),
    "indictts_hi": Source("SPRINGLab/IndicTTS-Hindi", "hi", "IndicTTS (IIT Madras)", "text",
                          fixed_speaker=None, gender="gender", note="Studio Hindi, 1 female and 1 male (stage 0 data)"),
    "globe_en_in": Source("MushanW/GLOBE_V2", "en", "CC0 (GLOBE, from Common Voice)", "transcript",
                          speaker="speaker_id", gender="gender", files="data/*.parquet",
                          keep={"accent": "India"}, note="Indian-accented English from many Common Voice speakers"),
    "rasa_hi": Source("ai4bharat/Rasa", "hi", "CC BY 4.0 (Rasa, AI4Bharat)", "text", gender="gender",
                      files="Hindi/train-*.parquet", note="Expressive studio Hindi, 2 voices (gated: accept the form)"),
}
COMMIT_GAP = 60   # seconds between commits to the Hub
STATE = "stage1_state.json"
STRING_COLUMNS = ["id", "source", "lang", "licence", "text", "speaker", "gender", "text_norm"]


def gender_of(value) -> str | None:
    """Sources code gender as 0/1, words or other numbers; keep it as text."""
    if value is None:
        return None
    return {0: "female", 1: "male"}.get(value, str(value))


def speaker_of(name: str, src: Source, rec: dict, shard: str) -> str:
    if src.speaker:
        return f"{name}_{rec.get(src.speaker)}"
    if src.speaker_from_path:
        base = os.path.basename((rec.get("audio") or {}).get("path") or "")
        match = re.match(r"(train_[a-z]+)_\d+\.wav$", base)
        return f"{name}_{match.group(1) if match else src.unnamed_speaker or shard}"
    if src.fixed_speaker:
        return src.fixed_speaker
    gender = rec.get(src.gender) if src.gender else None
    return f"{name}_{ {0: 'female', 1: 'male'}.get(gender, gender) or shard}"


def records(path: str, src: Source):
    """Rows of a local parquet shard, skipping rows that fail ``src.keep`` without decoding their audio."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for group in range(pf.num_row_groups):
        if src.keep:
            meta = pf.read_row_group(group, columns=list(src.keep)).to_pydict()
            wanted = [i for i in range(len(next(iter(meta.values()))))
                      if all(v in str(meta[c][i] or "") for c, v in src.keep.items())]
            if not wanted:
                continue
            table = pf.read_row_group(group).take(wanted)
        else:
            table = pf.read_row_group(group)
        yield from table.to_pylist()


def process_shard(name: str, remote: str, work: str) -> dict:
    """Download one source shard, clean it, write train/validation parquet; returns paths and stats."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download

    from ..audio import SAMPLE_RATE
    from ..text import normalize

    torch.set_num_threads(1)
    src = SOURCES[name]
    shard = Path(remote).stem.replace("-of-", "_of_")
    local = hf_hub_download(src.repo, remote, repo_type="dataset", local_dir=Path(work) / "download" / name)
    features = {"audio": {"_type": "Audio", "sampling_rate": SAMPLE_RATE}}
    for column in STRING_COLUMNS:
        features[column] = {"dtype": "string", "_type": "Value"}
    features.update(duration={"dtype": "float64", "_type": "Value"}, src_sr={"dtype": "int64", "_type": "Value"})
    schema = pa.schema([("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())]))]
                       + [(c, pa.string()) for c in STRING_COLUMNS]
                       + [("duration", pa.float64()), ("src_sr", pa.int64())],
                       metadata={"huggingface": json.dumps({"info": {"features": features}})})
    # Rows are written in small batches, so memory stays low however large the shard.
    buffers: dict[str, list] = {"train": [], "validation": []}
    writers: dict = {}
    targets: dict[str, Path] = {}

    def write(split: str, final: bool = False) -> None:
        if not buffers[split] or (len(buffers[split]) < 100 and not final):
            return
        if split not in writers:
            targets[split] = Path(work) / "out" / f"{split}-{name}-{shard}.parquet"
            targets[split].parent.mkdir(parents=True, exist_ok=True)
            writers[split] = pq.ParquetWriter(targets[split], schema)
        writers[split].write_table(pa.Table.from_pylist(buffers[split], schema=schema))
        buffers[split].clear()

    stats = {"kept": 0, "rejected": {}, "seconds": 0.0, "speakers": set()}
    for index, rec in enumerate(records(local, src), 1):
        utt_id = f"{name}_{shard}_{index:05d}"
        text = str(rec.get(src.text) or "").replace("|", "।").strip()
        try:
            data, sr = sf.read(io.BytesIO(rec["audio"]["bytes"]), dtype="float32")
            wav = clean_audio(data, sr)
        except Exception as err:  # a corrupt clip in the source is skipped, not fatal
            reason = f"decode:{type(err).__name__}"
            stats["rejected"][reason] = stats["rejected"].get(reason, 0) + 1
            continue
        seconds = wav.numel() / SAMPLE_RATE
        text_norm = normalize(text)
        reason = reject_reason(text_norm, seconds)
        if reason:
            stats["rejected"][reason] = stats["rejected"].get(reason, 0) + 1
            continue
        buf = io.BytesIO()
        sf.write(buf, np.clip(wav.numpy(), -1, 1), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        speaker = speaker_of(name, src, rec, shard)
        split = "train" if split_of(utt_id) == "train" else "validation"
        buffers[split].append({
            "audio": {"bytes": buf.getvalue(), "path": f"{utt_id}.flac"},
            "id": utt_id, "source": name, "lang": src.lang, "licence": src.licence, "text": text,
            "speaker": speaker, "gender": gender_of(rec.get(src.gender) if src.gender else None),
            "text_norm": text_norm, "duration": round(seconds, 3), "src_sr": int(sr)})
        write(split)
        stats["kept"] += 1
        stats["seconds"] += seconds
        stats["speakers"].add(speaker)
    os.remove(local)
    for split in buffers:
        write(split, final=True)
    for writer in writers.values():
        writer.close()
    outputs = [str(t) for t in targets.values()]
    stats["speakers"] = sorted(stats["speakers"])
    result = {"name": name, "remote": remote, "outputs": outputs, "stats": stats}
    # A finished shard leaves a note beside its files, so a restart uploads it instead of redoing it.
    done = Path(work) / "out" / f"{name}-{shard}.done.json"
    done.parent.mkdir(parents=True, exist_ok=True)
    done.with_suffix(".tmp").write_text(json.dumps(result))
    done.with_suffix(".tmp").rename(done)
    result["done"] = str(done)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="*", default=[], help=f"any of: {', '.join(SOURCES)}")
    ap.add_argument("--repo", default="sauravssss/voice-model-stage1")
    ap.add_argument("--work", default="data/stage1_work", help="scratch directory for shards in flight")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, help="only the first N shards of each source (for a trial)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for name, src in SOURCES.items():
            print(f"{name:18s} {src.lang:9s} {src.repo:40s} {src.note}")
        return

    from huggingface_hub import CommitOperationAdd, HfApi, HfFileSystem

    api, fs = HfApi(), HfFileSystem()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work / "download", ignore_errors=True)
    state_path = work / STATE
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    # A shard an interrupted run finished but did not upload is kept (it has a .done.json note);
    # any other file in out/ is half written and is rebuilt.
    resumed: list[tuple[str, dict]] = []
    keep: set[str] = set()
    for done in sorted((work / "out").glob("*.done.json")):
        result = json.loads(done.read_text())
        key = f"{result['name']}:{result['remote']}"
        if key not in state and all(os.path.exists(o) for o in result["outputs"]):
            result["done"] = str(done)
            resumed.append((key, result))
            keep.update([*result["outputs"], str(done)])
    for leftover in (work / "out").glob("*") if (work / "out").exists() else []:
        if str(leftover) not in keep:
            leftover.unlink()
    resumed_keys = {key for key, _ in resumed}
    jobs = []
    for name in args.sources:
        src = SOURCES[name]
        shards = sorted(p.split(f"datasets/{src.repo}/", 1)[1] for p in fs.glob(f"datasets/{src.repo}/{src.files}"))
        jobs += [(name, s) for s in shards[: args.limit] if f"{name}:{s}" not in state and f"{name}:{s}" not in resumed_keys]
    print(f"{len(jobs)} shards to process, {len(resumed)} finished ones to upload", flush=True)

    pending: list[tuple[str, dict]] = list(resumed)
    last_commit = [0.0]   # the Hub rate-limits commits, so finished shards are committed together

    def flush() -> None:
        if not pending:
            return
        ops = [CommitOperationAdd(f"data/{Path(p).name}", p) for _, r in pending for p in r["outputs"]]
        for attempt in range(8):
            try:
                if ops:
                    api.create_commit(args.repo, repo_type="dataset", operations=ops,
                                      commit_message=f"Add {len(pending)} shards ({pending[0][1]['name']} ...)")
                break
            except Exception as err:  # transient Hub errors: wait and retry
                print(f"upload failed ({err}); retrying", flush=True)
                time.sleep(60 * (attempt + 1))   # 429 (too many commits) needs minutes, not seconds
        else:
            raise SystemExit("upload kept failing")
        last_commit[0] = time.monotonic()
        for key, result in pending:
            for p in [*result["outputs"], result.get("done")]:
                if p and os.path.exists(p):
                    os.remove(p)
            state[key] = {k: v for k, v in result["stats"].items()}
        state_path.write_text(json.dumps(state))
        pending.clear()

    flush()   # shards finished by an earlier run but not uploaded

    # Shards in flight plus shards waiting to be uploaded never exceed `workers`, so the disk holds
    # at most about `workers` shards however slow the upload is. Commits are at least a minute apart.
    queue = iter(jobs)
    with ProcessPoolExecutor(args.workers) as pool:
        futures: dict = {}

        def top_up() -> None:
            while len(futures) + len(pending) < args.workers:
                job = next(queue, None)
                if job is None:
                    return
                futures[pool.submit(process_shard, job[0], job[1], str(work))] = f"{job[0]}:{job[1]}"

        top_up()
        while futures or pending:
            finished, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED) if futures else (set(), None)
            for future in finished:
                key = futures.pop(future)
                try:
                    result = future.result()
                except Exception as err:  # e.g. a dropped connection: skip, a later run retries the shard
                    print(f"{key}: failed ({type(err).__name__}: {err}); will retry on the next run", flush=True)
                    continue
                s = result["stats"]
                print(f"{key}: kept {s['kept']}, {s['seconds'] / 3600:.2f} h, "
                      f"{len(s['speakers'])} speakers, rejected {s['rejected']}", flush=True)
                pending.append((key, result))
            if pending and (time.monotonic() - last_commit[0] >= COMMIT_GAP or not futures
                            or len(pending) >= args.workers):
                if not futures:
                    time.sleep(max(0.0, COMMIT_GAP - (time.monotonic() - last_commit[0])))
                flush()   # upload finished shards soon, so a restart loses little
            top_up()
    flush()

    totals: dict[str, dict] = {}
    for key, s in state.items():
        t = totals.setdefault(key.split(":")[0], {"clips": 0, "hours": 0.0, "speakers": set()})
        t["clips"] += s["kept"]
        t["hours"] += s["seconds"] / 3600
        t["speakers"].update(s["speakers"])
    summary = {k: {"clips": v["clips"], "hours": round(v["hours"], 2), "speakers": len(v["speakers"])}
               for k, v in totals.items()}
    (work / "stats.json").write_text(json.dumps(summary, indent=1))
    api.upload_file(path_or_fileobj=str(work / "stats.json"), path_in_repo="stats.json", repo_id=args.repo,
                    repo_type="dataset", commit_message="Update statistics")
    print(json.dumps(summary, indent=1))
    shutil.rmtree(work / "download", ignore_errors=True)


if __name__ == "__main__":
    main()
