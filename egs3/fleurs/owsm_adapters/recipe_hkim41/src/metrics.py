"""Recipe-specific metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import jiwer

from espnet3.systems.asr.metrics.cer import CER


class CERNoSpace(CER):
    """CER with all whitespace removed from reference and hypothesis.

    FLEURS references for unsegmented scripts (cmn, yue, jpn, tha, ...) contain
    spaces the model does not emit, which the plain CER counts as errors.
    """

    def _clean(self, text: str) -> str:
        cleaned = "".join(self.cleaner(text).split())
        return cleaned if cleaned else "."

    def __call__(self, data: Dict[str, Path], test_name: str, inference_dir: Path) -> Dict[str, float]:
        refs, hyps = [], []
        for _, row in self.iter_inputs(data, self.ref_key, self.hyp_key):
            refs.append(self._clean(row[self.ref_key]))
            hyps.append(self._clean(row[self.hyp_key]))
        details = jiwer.process_characters(refs, hyps)
        test_dir = Path(inference_dir) / test_name
        test_dir.mkdir(parents=True, exist_ok=True)
        with (test_dir / "cer_nospace_alignment").open("w", encoding="utf-8") as f:
            f.write(jiwer.visualize_alignment(details))
        return {"CER_nospace": round(jiwer.cer(refs, hyps) * 100, 2)}
