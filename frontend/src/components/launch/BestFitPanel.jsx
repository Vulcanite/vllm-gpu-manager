import { useEffect, useId, useRef, useState } from 'react';
import { Sparkles } from 'lucide-react';

import { getBestFit, getErrorDetail } from '../../lib/api.js';
import { validateBestFitWorkload } from '../../lib/bestFit.js';
import { formatBytes } from '../../lib/format.js';

const STATUS_LABELS = {
  recommended: 'Recommended',
  limited_context: 'Limited context',
  requested_target_not_met: 'Requested target not met',
  cannot_fit: 'Cannot fit currently',
  cannot_estimate: 'Cannot estimate reliably',
};

export const BestFitPanel = ({ model, constraints, selectedGpuIds, pinned = false, profiles = [], disabled = false, onApply }) => {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [purpose, setPurpose] = useState('conversation');
  const [target, setTarget] = useState('');
  const [gpuMode, setGpuMode] = useState(pinned ? 'selected' : 'automatic');
  const [advanced, setAdvanced] = useState(false);
  const [concurrent, setConcurrent] = useState('1');
  const [typical, setTypical] = useState('0');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const request = useRef({ generation: 0, controller: null });
  const unavailable = disabled || !model;
  const selectedProfile = profiles.find((profile) => profile.purpose === purpose);
  const selectedIDsKey = JSON.stringify(selectedGpuIds);
  const available = !unavailable && profiles.length > 0;

  useEffect(() => {
    const active = request.current;
    return () => { active.controller?.abort(); };
  }, []);
  // A device disappearing while the dialog is open cannot leave an applicable
  // proposal targeting it. Compare identity below without resetting on polling.
  const resultApplies = result && result.selectedIDsKey === selectedIDsKey;

  const invalidate = () => {
    request.current.generation += 1;
    request.current.controller?.abort();
    setLoading(false);
    setResult(null);
    setError('');
  };
  const toggleOpen = () => { invalidate(); setOpen(!open); };

  const calculate = async () => {
    invalidate();
    const workloadError = validateBestFitWorkload({ purpose, target, concurrent: advanced ? concurrent : 1, typical: advanced ? typical : 0 });
    if (workloadError) { setError(workloadError); return; }
    if (gpuMode === 'selected' && selectedGpuIds.length === 0) { setError('Select at least one GPU first.'); return; }
    const controller = new AbortController();
    const generation = request.current.generation;
    request.current.controller = controller;
    setLoading(true);
    try {
      const response = await getBestFit({
        model, purpose,
        target_context: purpose === 'custom' ? Number(target) : 0,
        gpu_mode: gpuMode,
        gpu_ids: gpuMode === 'selected' ? selectedGpuIds : [],
        concurrent_requests: advanced ? Number(concurrent) : 1,
        typical_tokens: advanced ? Number(typical) : 0,
        constraints,
      }, controller.signal);
      if (!controller.signal.aborted && generation === request.current.generation) {
        setResult({ ...response.data, selectedIDsKey });
      }
    } catch (err) {
      if (!controller.signal.aborted && generation === request.current.generation) setError(getErrorDetail(err, 'Unable to calculate Best fit.'));
    } finally {
      if (!controller.signal.aborted && generation === request.current.generation) setLoading(false);
    }
  };
  const apply = () => {
    try { onApply(result.proposal); } catch (err) { setError(err.message); }
  };

  return (
    <section className="best-fit-panel" aria-label="Best fit deployment assistant" onKeyDown={(event) => {
      // These controls live inside the deploy form. Enter in an assistant input
      // must calculate, not submit the outer form and open deployment review.
      if (event.key === 'Enter' && event.target.tagName === 'INPUT') {
        event.preventDefault();
        if (available && !loading) calculate();
      }
    }}>
      <button className="btn btn-outline btn-compact" type="button" onClick={toggleOpen} disabled={unavailable} aria-expanded={open} aria-controls={`${id}-content`}>
        <Sparkles size={14} aria-hidden="true" /> Best fit
      </button>
      {open && (
        <div id={`${id}-content`} className="best-fit-content">
          <p className="text-sm text-secondary">Suggest settings for this model using current GPU memory. Manual deployment remains available.</p>
          <div className="form-grid">
            <div className="form-group">
              <label className="form-label" htmlFor={`${id}-purpose`}>Purpose</label>
              <select id={`${id}-purpose`} className="form-control" value={purpose} onChange={(event) => { invalidate(); setPurpose(event.target.value); }}>
                {profiles.map((profile) => <option key={profile.purpose} value={profile.purpose}>{profile.label}</option>)}
              </select>
              {selectedProfile?.preferred_context > 0 && <p className="text-sm text-secondary">Prefer up to {selectedProfile.preferred_context.toLocaleString()} tokens when feasible—not a minimum requirement.</p>}
              {!profiles.length && <p className="text-sm text-warning">Sizing profiles are unavailable. Reload the dashboard to retry.</p>}
            </div>
            <div className="form-group">
              <label className="form-label" htmlFor={`${id}-gpu`}>GPU selection</label>
              <select id={`${id}-gpu`} className="form-control" value={gpuMode} onChange={(event) => { invalidate(); setGpuMode(event.target.value); }}>
                <option value="automatic">Automatic placement</option>
                <option value="selected">Keep selected GPUs ({selectedGpuIds.join(', ') || 'none'})</option>
              </select>
            </div>
          </div>
          {purpose === 'custom' && <div className="form-group">
            <label className="form-label" htmlFor={`${id}-target`}>Requested context (exact tokens)</label>
            <input id={`${id}-target`} className="form-control" type="number" min="1" max="16777216" step="1" value={target} onChange={(event) => { invalidate(); setTarget(event.target.value); }} />
          </div>}
          <label className="checkbox-label">
            <input type="checkbox" checked={advanced} onChange={(event) => { invalidate(); setAdvanced(event.target.checked); }} /> Advanced workload assumptions
          </label>
          {advanced && <div className="form-grid">
            <div className="form-group">
              <label className="form-label" htmlFor={`${id}-requests`}>Expected simultaneous requests</label>
              <input id={`${id}-requests`} className="form-control" type="number" min="1" max="256" step="1" value={concurrent} onChange={(event) => { invalidate(); setConcurrent(event.target.value); }} />
            </div>
            <div className="form-group">
              <label className="form-label" htmlFor={`${id}-tokens`}>Typical total tokens per request</label>
              <input id={`${id}-tokens`} className="form-control" type="number" min="0" max="16777216" step="1" value={typical} onChange={(event) => { invalidate(); setTypical(event.target.value); }} />
              <p className="text-sm text-secondary">Includes system prompt, history, tools, documents, and generated output.</p>
            </div>
          </div>}
          <p className="text-sm text-secondary">{advanced ? 'Estimate one maximum-length request OR the stated typical concurrent workload, not all requests at full length.' : 'Default: one full-length request. Concurrent capacity varies; Max Num Seqs alone does not guarantee it.'}</p>
          <button className="btn btn-outline btn-compact" type="button" disabled={!available || loading} onClick={calculate}>{loading ? 'Calculating…' : 'Calculate settings'}</button>
          <div role="status" aria-live="polite">{loading && <p>Reading current GPU availability…</p>}</div>
          {error && <div className="alert alert-danger" role="alert">{error}</div>}
          {resultApplies && <div className="best-fit-result" role="status" aria-live="polite">
            <h3>{STATUS_LABELS[result.status] || 'Best fit result'}</h3>
            {result.proposal && <dl className="best-fit-summary">
              <dt>Suggested context</dt><dd>{result.proposal.max_len.toLocaleString()} tokens</dd>
              <dt>GPUs</dt><dd>{result.proposal.gpu_ids.join(', ')} · {result.proposal.parallelism_mode}</dd>
              <dt>Memory utilization</dt><dd>{result.proposal.mem_util} per GPU</dd>
            </dl>}
            <p className="text-sm">Context: {result.targets.context_outcome.replaceAll('_', ' ')} · Workload: {result.targets.workload_outcome.replaceAll('_', ' ')}</p>
            <ul>{result.reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul>
            {result.resources.length > 0 && <details>
              <summary>Per-GPU memory estimates</summary>
              {result.resources.map((resource) => <dl key={resource.gpu_id} className="best-fit-summary">
                <dt>GPU {resource.gpu_id} budget</dt><dd>{formatBytes(resource.budget_bytes)}</dd>
                <dt>Weights / KV pool</dt><dd>{formatBytes(resource.weights_bytes)} / {formatBytes(resource.kv_bytes)}</dd>
                <dt>Runtime reserve / spare budget</dt><dd>{formatBytes(resource.runtime_reserve_bytes)} / {formatBytes(resource.headroom_bytes)}</dd>
                <dt>Host reserve outside vLLM</dt><dd>{formatBytes(resource.host_reserve_bytes)}</dd>
              </dl>)}
            </details>}
            <p className="text-sm text-secondary">{result.assumptions.description}</p>
            <ul className="text-sm text-secondary">{result.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>
            <p className="text-sm text-secondary">Calculated {new Date(result.calculated_at).toLocaleString()}. This proposal does not reserve GPUs.</p>
            {result.proposal && <button type="button" className="btn btn-primary btn-compact" onClick={apply} disabled={unavailable || loading}>Apply settings</button>}
          </div>}
        </div>
      )}
    </section>
  );
};
