// Read-only clock correlation. No capture, inference, audio reads or guessed endpoints.
import { parseArgs } from 'node:util';
import { writeFile } from 'node:fs/promises';
const exact = n => Number.isSafeInteger(n) && n >= 0;
const requireThat = (condition, message) => { if (!condition) throw Error(message); };

export function correlate(record, scopes, label) {
  const boundary = record.capture_boundary, origin = boundary?.capture_origin;
  requireThat(boundary?.source === 'client_silero' && boundary.complete && origin?.run_id && exact(origin.generation), 'Missing complete clocked capture');
  requireThat([boundary.start_sample, boundary.end_sample, origin.history_start_sample, record.samples].every(exact) &&
    boundary.start_sample >= origin.history_start_sample && boundary.end_sample - boundary.start_sample === record.samples && record.sample_rate === 24000, 'Invalid history clock/length/rate');
  const matches = scopes.filter(s => s.type === 'audio_scope' && s.format === 'ears-wake-audio-scope/1' && s.run_id === origin.run_id && s.generation === origin.generation);
  requireThat(matches.length === 1, 'Missing or ambiguous live wake scope');
  const scope = matches[0];
  requireThat(scope.detector_rate === 16000 && scope.source_rate === 24000 &&
    [scope.detector_at_sample, scope.source_start_sample, scope.source_end_sample].every(exact), 'Invalid wake clock/rate');
  const sourceAt = Number(BigInt(scope.detector_at_sample) * 3n / 2n);
  requireThat(exact(sourceAt) && sourceAt >= scope.source_start_sample && sourceAt <= scope.source_end_sample, 'Detector endpoint outside delivered source');
  const inClip = Number(BigInt(origin.history_start_sample) + BigInt(sourceAt) - BigInt(scope.source_start_sample) - BigInt(boundary.start_sample));
  requireThat(exact(inClip) && inClip < record.samples, 'Detector endpoint not covered by this clip');
  const result = { clipId: record.id, sessionId: record.session_id, runId: origin.run_id, generation: origin.generation,
    audioPath: record.audio_path, sha256: record.sha256, samples: record.samples, sampleRate: record.sample_rate,
    detectorSampleInClip: inClip, detectorMsInClip: inClip / 24, classifierFrameMs: 80, endpointLabel: 'pending' };
  if (label) {
    requireThat(exact(label.wake_end_sample) && label.wake_end_sample < record.samples, 'Endpoint label outside source');
    requireThat(label.first_word_start_sample == null || (exact(label.first_word_start_sample) && label.first_word_start_sample >= label.wake_end_sample && label.first_word_start_sample < record.samples), 'Invalid follow-on word label');
    requireThat(exact(label.uncertainty_samples) && label.uncertainty_samples <= record.samples, 'Explicit label uncertainty required');
    Object.assign(result, { endpointLabel: 'caller-reviewed', group: label.group ?? 'unspecified',
      wakeEndSample: label.wake_end_sample, endAfterDetectionMs: (label.wake_end_sample - inClip) / 24,
      firstWordAfterDetectionMs: label.first_word_start_sample == null ? null : (label.first_word_start_sample - inClip) / 24,
      labelUncertaintyMs: label.uncertainty_samples / 24 });
  }
  return result;
}

export function summarize(rows) {
  const values = rows.filter(r => r.endpointLabel === 'caller-reviewed').map(r => r.endAfterDetectionMs).sort((a, b) => a - b);
  const percentile = p => values[Math.max(0, Math.ceil(values.length * p) - 1)];
  return { clips: rows.length, measured: values.length, endAfterDetectionMs: values.length ? {
    min: values[0], median: percentile(0.5), p90: percentile(0.9), max: values.at(-1),
  } : null, note: 'Positive offset means detection preceded the labelled wake end. This sitting is not a universal trimming policy.' };
}

async function jsonLines(path) {
  const file = Bun.file(path);
  requireThat(file.size <= 64 * 1024 * 1024, 'Metadata exceeds 64 MiB; supply an explicitly bounded snapshot');
  return (await file.text()).split('\n').filter(l => l.trim()).map(JSON.parse);
}

if (import.meta.main) {
  const { values } = parseArgs({ options: {
    history: { type: 'string' }, 'wake-log': { type: 'string' }, 'run-id': { type: 'string' }, since: { type: 'string' },
    until: { type: 'string' }, labels: { type: 'string' }, out: { type: 'string' },
  } });
  for (const key of ['history', 'wake-log', 'run-id', 'since', 'until', 'out']) requireThat(values[key], 'Required --' + key);
  const since = Date.parse(values.since), until = Date.parse(values.until);
  requireThat(Number.isFinite(since) && Number.isFinite(until) && until > since, 'Explicit valid measurement time window required');
  const history = await jsonLines(values.history), scopes = await jsonLines(values['wake-log']);
  const labels = values.labels ? await Bun.file(values.labels).json() : {};
  const rows = [], rejected = [];
  for (const record of history) {
    const at = Date.parse(record.recorded_at);
    if (record.capture_boundary?.capture_origin?.run_id !== values['run-id'] || at < since || at > until) continue;
    try { rows.push(correlate(record, scopes, labels[record.id])); }
    catch (error) { rejected.push({ clipId: record.id, reason: error.message }); }
  }
  const report = { format: 'ears-wake-timing/1', runId: values['run-id'], since: values.since, until: values.until,
    summary: summarize(rows), groups: Object.fromEntries([...new Set(rows.map(r => r.group).filter(Boolean))].map(group => [group, summarize(rows.filter(r => r.group === group))])),
    rows, rejected, noAudioRead: true, asrTranscriptsAreNotAlignment: true, automaticTrimEnabled: false };
  await writeFile(values.out, JSON.stringify(report, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  console.log(JSON.stringify({ report: values.out, ...report.summary, rejected: rejected.length }));
}
