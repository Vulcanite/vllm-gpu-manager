// Only these fields may be changed by Apply. No spreading of a server payload
// into deployment state: keys, ports, precision, and other options stay intact.
export const applyBestFitProposal = (config, proposal) => {
  if (!proposal || !Number.isInteger(proposal.gpus) || proposal.gpus < 1
    || !Array.isArray(proposal.gpu_ids) || proposal.gpu_ids.length !== proposal.gpus
    || proposal.gpu_ids.some((id) => !Number.isInteger(id) || id < 0)
    || new Set(proposal.gpu_ids).size !== proposal.gpus
    || proposal.parallelism_mode !== 'tensor'
    || !Number.isInteger(proposal.max_len) || proposal.max_len < 1
    || !Number.isFinite(Number(proposal.mem_util)) || Number(proposal.mem_util) <= 0 || Number(proposal.mem_util) > 0.9) {
    throw new Error('The server returned an invalid Best fit proposal. Calculate again.');
  }
  return {
    ...config,
    gpus: proposal.gpus,
    gpuIds: [...proposal.gpu_ids],
    parallelismMode: proposal.parallelism_mode,
    mem: String(proposal.mem_util),
    maxLen: String(proposal.max_len),
  };
};

export const bestFitConstraints = (config) => ({
  dtype: config.dtype || 'auto',
  kv_cache_dtype: config.kvCacheDType || 'auto',
  parallelism_mode: config.parallelismMode || 'tensor',
  cpu_offload_gb: String(config.cpuOffloadGB || '0').trim() || '0',
  max_num_seqs: Number(config.maxNumSeqs) || 0,
  has_extra_args: Boolean(String(config.extraVLLMArgs || '').trim()),
  speculative: Boolean(String(config.speculativeConfig || '').trim()),
  expert_parallel: Boolean(config.enableExpertParallel),
  language_model_only: Boolean(config.languageModelOnly),
});

// Sizing-related edits remount the panel, aborting old requests and removing old
// proposals. Deliberately do not include GPU polling values: they are volatile
// snapshots, not an input edit; launch always rechecks actual resources.
export const bestFitInputKey = (config) => JSON.stringify({
  model: config.modelName,
  gpus: config.gpus,
  gpuIds: config.gpuIds,
  mem: config.mem,
  context: config.maxLen,
  constraints: bestFitConstraints(config),
});

export const validateBestFitWorkload = ({ purpose, target, concurrent, typical }) => {
  if (purpose === 'custom' && (!Number.isInteger(Number(target)) || Number(target) < 1 || Number(target) > 16777216)) {
    return 'Enter a Custom context between 1 and 16,777,216 tokens.';
  }
  if (!Number.isInteger(Number(concurrent)) || Number(concurrent) < 1 || Number(concurrent) > 256) {
    return 'Expected simultaneous requests must be between 1 and 256.';
  }
  if (!Number.isInteger(Number(typical)) || Number(typical) < 0 || Number(typical) > 16777216 || (Number(concurrent) > 1 && Number(typical) < 1)) {
    return 'Enter a typical total token count for concurrent requests (including output).';
  }
  return '';
};
