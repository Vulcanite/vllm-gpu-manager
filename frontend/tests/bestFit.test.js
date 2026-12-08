import { describe, expect, it } from 'vitest';
import { applyBestFitProposal, bestFitConstraints, bestFitInputKey, validateBestFitWorkload } from '../src/lib/bestFit.js';

const proposal = { gpus: 1, gpu_ids: [7], parallelism_mode: 'tensor', mem_util: '0.60', max_len: 8192 };

describe('Best fit safe apply', () => {
  it('changes only the allowlisted deployment fields without mutating state', () => {
    const config = { modelName: 'test/model', port: '9000', serverApiKey: 'secret', trustRemoteCode: false, extraVLLMArgs: '--some-flag', dtype: 'auto', parser: 'hermes', kvCacheDType: 'auto', cpuOffloadGB: '0', speculativeConfig: '', bindIP: '127.0.0.1' };
    const next = applyBestFitProposal(config, { ...proposal, port: 123, serverApiKey: 'changed', trustRemoteCode: true });
    for (const field of Object.keys(config)) expect(next[field]).toEqual(config[field]);
    expect(next.gpuIds).toEqual([7]);
    expect(next.mem).toBe('0.60');
    expect(next.maxLen).toBe('8192');
    expect(config.gpuIds).toBeUndefined();
    expect(next.gpuIds).not.toBe(proposal.gpu_ids);
  });
  it.each([
    null, { ...proposal, gpus: 2 }, { ...proposal, gpu_ids: [-1] },
    { ...proposal, gpu_ids: [7, 7], gpus: 2 }, { ...proposal, max_len: 0 },
    { ...proposal, mem_util: 'NaN' }, { ...proposal, mem_util: '1' },
    { ...proposal, parallelism_mode: 'pipeline' },
  ])('rejects invalid proposals: %j', (invalid) => expect(() => applyBestFitProposal({}, invalid)).toThrow());
});

describe('Best fit input identity and assumptions', () => {
  it('invalidates sizing edits but not unrelated security/port changes', () => {
    const config = { modelName: 'test/model', gpuIds: [3], gpus: 1, mem: '0.5', maxLen: '32768', dtype: 'auto' };
    const original = bestFitInputKey(config);
    for (const patch of [{ modelName: 'test/other' }, { gpuIds: [5] }, { mem: '.6' }, { maxLen: '8192' }, { dtype: 'float16' }, { speculativeConfig: '{}' }, { extraVLLMArgs: '--flag' }, { maxNumSeqs: '1' }]) expect(bestFitInputKey({ ...config, ...patch })).not.toBe(original);
    expect(bestFitInputKey({ ...config, port: '9000', serverApiKey: 'secret' })).toBe(original);
    expect(bestFitConstraints(config)).not.toHaveProperty('serverApiKey');
  });
  it('validates exact Custom targets and concurrency assumptions', () => {
    expect(validateBestFitWorkload({ purpose: 'custom', target: '', concurrent: 1, typical: 0 })).not.toBe('');
    expect(validateBestFitWorkload({ purpose: 'coding', concurrent: 4, typical: 0 })).not.toBe('');
    expect(validateBestFitWorkload({ purpose: 'coding', concurrent: 1.5, typical: 2048 })).not.toBe('');
    expect(validateBestFitWorkload({ purpose: 'custom', target: 12345, concurrent: 4, typical: 2048 })).toBe('');
  });
});


describe('Best fit CPU offload normalization', () => {
  it.each([['4 ', '4'], [' 4', '4'], ['\t4\n', '4'], [' 0 ', '0'], ['  ', '0'], ['', '0']])('trims %j to %j before sending constraints', (raw, expected) => {
    expect(bestFitConstraints({ cpuOffloadGB: raw }).cpu_offload_gb).toBe(expected);
  });
});
