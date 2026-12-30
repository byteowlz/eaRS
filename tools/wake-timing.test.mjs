import { expect, test } from 'bun:test';
import { correlate, summarize } from './wake-timing.mjs';
const record = { id: 'clip', session_id: 'session', sample_rate: 24000, samples: 30000, sha256: 'a'.repeat(64), audio_path: 'audio/clip.wav', capture_boundary: {
  source: 'client_silero', start_sample: 102000, end_sample: 132000, complete: true,
  capture_origin: { run_id: 'run-a', generation: 42, history_start_sample: 100000 },
} };
const scope = { type: 'audio_scope', format: 'ears-wake-audio-scope/1', run_id: 'run-a', generation: 42, detector_rate: 16000, detector_at_sample: 32001, source_rate: 24000, source_start_sample: 12000, source_end_sample: 60000 };

test('joins source clocks, not file order, transcript arrival or wall-clock proximity', () => {
  const row = { ...record, samples: 50000, capture_boundary: { ...record.capture_boundary, end_sample: 152000 } };
  const result = correlate(row, [{ ...scope, run_id: 'old-run' }, scope]);
  expect(result.detectorSampleInClip).toBe(34001);
});

test('exact mapping after crop and fractional 16k->24k endpoint conversion', () => {
  const row = { ...record, samples: 50000, capture_boundary: { ...record.capture_boundary, end_sample: 152000 } };
  const result = correlate(row, [scope]);
  expect(result.detectorSampleInClip).toBe(34001);
  const measured = correlate(row, [scope], { group: 'continuous', wake_end_sample: 35201, first_word_start_sample: 35441, uncertainty_samples: 240 });
  expect(measured.endAfterDetectionMs).toBe(50);
  expect(measured.firstWordAfterDetectionMs).toBe(60);
  expect(measured.labelUncertaintyMs).toBe(10);
});

test('refuses absent, stale, duplicate, incomplete or missing source scope rather than guessing', () => {
  const row = { ...record, samples: 50000, capture_boundary: { ...record.capture_boundary, end_sample: 152000 } };
  for (const [r, scopes] of [[record, [scope]], [row, []], [row, [scope, scope]], [{ ...row, capture_boundary: { ...row.capture_boundary, capture_origin: undefined } }, [scope]], [{ ...row, capture_boundary: { ...row.capture_boundary, complete: false } }, [scope]], [row, [{ ...scope, generation: 41 }]], [row, [{ ...scope, source_end_sample: 32000 }]]]) {
    expect(() => correlate(r, scopes)).toThrow();
  }
});

test('manual labels are bounded and summary never invents endpoints from VAD padding', () => {
  const row = { ...record, samples: 50000, capture_boundary: { ...record.capture_boundary, end_sample: 152000 } };
  for (const label of [{ wake_end_sample: 60000 }, { wake_end_sample: 35000, first_word_start_sample: 34000 }, { wake_end_sample: 35000, uncertainty_samples: -1 }]) expect(() => correlate(row, [scope], label)).toThrow();
  const bare = correlate(row, [scope]);
  expect(summarize([bare]).measured).toBe(0);
  expect(summarize([bare]).endAfterDetectionMs).toBeNull();
  const measured = correlate(row, [scope], { wake_end_sample: 35201, uncertainty_samples: 0 });
  expect(summarize([bare, measured]).endAfterDetectionMs).toEqual({ min: 50, median: 50, p90: 50, max: 50 });
});
