"""Score the long-form utterances of finished pass 1 shards with Frontia LID.

For each shard, the utterance spans in pass1/<lang>/<shard>/all_data.jsonl.gz
are cut from the re-streamed audio and classified by
espnet/frontia-lid-177-specaug-v1.0. Writes, next to the pass 1 output:

    lid_frontia.jsonl.gz   utt_id, top-5 languages and their probabilities
    FRONTIA_DONE           written last; a shard without it is incomplete

Nothing else in the work dir changes. The model needs the MFA E-Branchformer
encoder, so run with the frontia-lid worktree first on PYTHONPATH.

    python frontia_score.py --work_dir /work/hdd/bbjs/sjin2/yodas3 \
        --todo shards.tsv --first 1 --count 5 [--source yodas2]
"""

import argparse
import gzip
import json
import logging
import queue
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from huggingface_hub import snapshot_download  # noqa: E402
from yodas3_io import FS, decode, recordings  # noqa: E402

from espnet3.systems.esp2_lid.src.speech2language import Speech2Language  # noqa: E402

REPO = "espnet/frontia-lid-177-specaug-v1.0"
MAX_BATCH_SEC = 480
TOPK = 5


def load_model():
    root = snapshot_download(REPO)
    tag = REPO.split("/")[-1]
    return Speech2Language(
        f"{root}/exp/{tag}/config.yaml",
        f"{root}/exp/{tag}/model.pth",
        f"{root}/exp/stats/train/lang2utt",
        device="cuda",
    )


@torch.inference_mode()
def classify(s2l, wavs):
    padded, lengths, _ = s2l._prepare_speech(wavs)
    embd, _ = s2l.model(
        speech=padded, speech_lengths=lengths, lid_labels=None, extract_embd=True
    )
    prob, idx = s2l.model.loss.linear(embd).softmax(-1).topk(TOPK, dim=-1)
    return [
        ([s2l.languages[i] for i in row_i], [round(p, 4) for p in row_p])
        for row_i, row_p in zip(idx.cpu().tolist(), prob.cpu().tolist())
    ]


def produce(lang, shard, source, by_wav, q, stats):
    """Queue (utterance, waveform) for every span of the shard, then None."""
    pool = ThreadPoolExecutor(8)
    futures = []
    try:
        for wav_id, _, data in recordings(lang, shard, source, wanted=by_wav.keys()):
            if data is not None:
                futures.append((wav_id, pool.submit(decode, data)))
            while futures and (futures[0][1].done() or len(futures) > 16):
                wav_id0, fut = futures.pop(0)
                put_spans(by_wav[wav_id0], fut, q, stats)
        for wav_id0, fut in futures:
            put_spans(by_wav[wav_id0], fut, q, stats)
    except Exception as e:
        stats["producer_error"] = repr(e)[:300]
    finally:
        pool.shutdown(wait=False)
        q.put(None)


def put_spans(utts, fut, q, stats):
    try:
        audio = fut.result()
    except Exception as e:
        stats["decode_failed"] += 1
        logging.warning(f"decode failed: {e!r}"[:200])
        return
    for u in utts:
        seg = audio[int(float(u["start_time"]) * FS) : int(float(u["end_time"]) * FS)]
        if len(seg):
            q.put((u["utt_id"], seg.copy()))


def score_shard(s2l, work_dir, lang, shard, source):
    d = work_dir / "pass1" / lang / shard
    if (d / "FRONTIA_DONE").exists():
        return "skip"
    if not (d / "DONE").exists():
        raise RuntimeError(f"pass 1 of {lang}/{shard} has no DONE")
    by_wav = defaultdict(list)
    n_utt = 0
    with gzip.open(d / "all_data.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            u = json.loads(line)
            by_wav[u["wav_id"]].append(u)
            n_utt += 1
    stats = {"lang": lang, "shard": shard, "n_utt": n_utt, "n_scored": 0, "decode_failed": 0}
    t0 = time.time()
    tmp = d / ".lid_frontia.jsonl.gz.tmp"
    if not n_utt:
        gzip.open(tmp, "wt").close()
        tmp.rename(d / "lid_frontia.jsonl.gz")
        (d / "FRONTIA_DONE").write_text(json.dumps(stats) + "\n")
        return "ok"
    q = queue.Queue(maxsize=2000)
    threading.Thread(
        target=produce, args=(lang, shard, source, by_wav, q, stats), daemon=True
    ).start()
    with gzip.open(tmp, "wt", encoding="utf-8") as out:
        def flush(batch):
            for (utt_id, _), (langs, probs) in zip(
                batch, classify(s2l, [w for _, w in batch])
            ):
                out.write(json.dumps({"utt_id": utt_id, "top": langs, "prob": probs}) + "\n")
                stats["n_scored"] += 1

        # every item is padded to the longest, so cap the padded size
        batch, longest = [], 0.0
        while (item := q.get()) is not None:
            sec = len(item[1]) / FS
            if batch and (len(batch) + 1) * max(longest, sec) > MAX_BATCH_SEC:
                flush(batch)
                batch, longest = [], 0.0
            batch.append(item)
            longest = max(longest, sec)
        if batch:
            flush(batch)
    stats["wall"] = round(time.time() - t0, 1)
    logging.info(json.dumps(stats))
    if "producer_error" in stats or stats["n_scored"] < n_utt:
        raise RuntimeError(f"{lang}/{shard}: scored {stats['n_scored']} of {n_utt}: {stats}")
    tmp.rename(d / "lid_frontia.jsonl.gz")
    (d / "FRONTIA_DONE").write_text(json.dumps(stats) + "\n")
    return "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--todo", type=Path, required=True, help="lang<TAB>shard lines")
    parser.add_argument("--first", type=int, required=True, help="1-based first line")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--source", choices=("yodas3", "yodas2"), default="yodas3")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lines = args.todo.read_text().splitlines()[args.first - 1 : args.first - 1 + args.count]
    s2l = load_model()
    failed = 0
    for line in lines:
        lang, shard = line.split("\t")[:2]
        print(f"=== frontia {lang} {shard} {time.strftime('%FT%T')}", flush=True)
        try:
            score_shard(s2l, args.work_dir, lang, shard, args.source)
        except Exception as e:
            failed += 1
            print(f"=== FAILED frontia {lang} {shard}: {e!r}"[:400], flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
