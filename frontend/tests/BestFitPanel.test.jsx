import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { BestFitPanel } from '../src/components/launch/BestFitPanel.jsx';
import { getBestFit } from '../src/lib/api.js';

vi.mock('../src/lib/api.js', () => ({ getBestFit: vi.fn(), getErrorDetail: (error) => error.message }));
const profiles = [
  { purpose: 'conversation', label: 'Conversation', preferred_context: 32768 },
  { purpose: 'coding', label: 'Coding', preferred_context: 65536 },
  { purpose: 'custom', label: 'Custom', preferred_context: 0 },
];
const result = {
  status: 'limited_context', proposal: { gpus: 1, gpu_ids: [3], parallelism_mode: 'tensor', mem_util: '0.60', max_len: 8192 },
  targets: { context_outcome: 'below_preferred', workload_outcome: 'met_under_assumptions' },
  reasons: ['Next tier exceeds the available budget.'], warnings: ['Not a GPU reservation.'], resources: [],
  assumptions: { description: 'One full-length request.' }, calculated_at: '2026-12-08T10:00:00Z',
};
const props = { model: 'test/model', constraints: { dtype: 'auto' }, selectedGpuIds: [3], profiles };
const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };

afterEach(cleanup);
beforeEach(() => vi.clearAllMocks());

describe('Best fit deployment interaction', () => {
  it('calculates read-only, then applies only after explicit confirmation', async () => {
    const onApply = vi.fn(); getBestFit.mockResolvedValue({ data: result });
    render(<BestFitPanel {...props} onApply={onApply} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Best fit' }));
    await user.click(screen.getByRole('button', { name: 'Calculate settings' }));
    expect(await screen.findByRole('heading', { name: 'Limited context' })).toBeTruthy();
    expect(screen.getByText('8,192 tokens')).toBeTruthy();
    expect(onApply).not.toHaveBeenCalled();
    expect(getBestFit.mock.calls[0][0]).toMatchObject({ gpu_mode: 'automatic', concurrent_requests: 1, typical_tokens: 0 });
    await user.click(screen.getByRole('button', { name: 'Apply settings' }));
    expect(onApply).toHaveBeenCalledWith(result.proposal);
  });
  it('respects pinned GPUs and accepts an exact custom target', async () => {
    getBestFit.mockResolvedValue({ data: result });
    render(<BestFitPanel {...props} pinned onApply={vi.fn()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    fireEvent.change(screen.getByLabelText('Purpose'), { target: { value: 'custom' } });
    fireEvent.change(screen.getByLabelText('Requested context (exact tokens)'), { target: { value: '12345' } });
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    await screen.findByRole('button', { name: 'Apply settings' });
    expect(getBestFit.mock.calls[0][0]).toMatchObject({ target_context: 12345, gpu_mode: 'selected', gpu_ids: [3] });
  });
  it('rejects invalid concurrent workload input without calling the API', async () => {
    render(<BestFitPanel {...props} onApply={vi.fn()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    await userEvent.click(screen.getByLabelText('Advanced workload assumptions'));
    fireEvent.change(screen.getByLabelText('Expected simultaneous requests'), { target: { value: '4' } });
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    expect(screen.getByRole('alert').textContent).toContain('typical total token');
    expect(getBestFit).not.toHaveBeenCalled();
  });
  it('invalidates and ignores a late response after purpose changes', async () => {
    const pending = deferred(); getBestFit.mockReturnValue(pending.promise);
    render(<BestFitPanel {...props} onApply={vi.fn()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    const signal = getBestFit.mock.calls[0][1];
    fireEvent.change(screen.getByLabelText('Purpose'), { target: { value: 'coding' } });
    expect(signal.aborted).toBe(true);
    await act(async () => pending.resolve({ data: result }));
    expect(screen.queryByRole('button', { name: 'Apply settings' })).toBeNull();
  });
  it('aborts on close and unmount and can calculate again after reopening', async () => {
    const pending = deferred(); getBestFit.mockReturnValue(pending.promise);
    const view = render(<BestFitPanel {...props} onApply={vi.fn()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    expect(screen.getByRole('button', { name: 'Calculating…' }).disabled).toBe(true);
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    expect(getBestFit.mock.calls[0][1].aborted).toBe(true);
    await act(async () => pending.resolve({ data: result }));
    getBestFit.mockResolvedValue({ data: result });
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    await screen.findByRole('button', { name: 'Apply settings' });
    view.unmount(); expect(getBestFit.mock.calls[1][1].aborted).toBe(true);
  });
  it('offers retry after an API failure, with no applicable unknown result', async () => {
    getBestFit.mockRejectedValueOnce(new Error('GPU unavailable')).mockResolvedValueOnce({ data: { ...result, status: 'cannot_estimate', proposal: null } });
    render(<BestFitPanel {...props} onApply={vi.fn()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    expect((await screen.findByRole('alert')).textContent).toContain('GPU unavailable');
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    await screen.findByRole('heading', { name: 'Cannot estimate reliably' });
    expect(screen.queryByRole('button', { name: 'Apply settings' })).toBeNull();
  });
  it('has a keyboard-operable toggle and disables assistance without a model', async () => {
    const view = render(<BestFitPanel {...props} onApply={vi.fn()} />);
    await userEvent.tab(); await userEvent.keyboard('{Enter}');
    expect(screen.getByRole('button', { name: 'Best fit' }).getAttribute('aria-expanded')).toBe('true');
    view.rerender(<BestFitPanel {...props} model="" onApply={vi.fn()} />);
    expect(screen.getByRole('button', { name: 'Best fit' }).disabled).toBe(true);
    expect(screen.getByRole('button', { name: 'Calculate settings' }).disabled).toBe(true);
  });
  it('removes the proposal when selected devices change', async () => {
    getBestFit.mockResolvedValue({ data: result });
    const view = render(<BestFitPanel {...props} onApply={vi.fn()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Best fit' }));
    await userEvent.click(screen.getByRole('button', { name: 'Calculate settings' }));
    await screen.findByRole('button', { name: 'Apply settings' });
    view.rerender(<BestFitPanel {...props} selectedGpuIds={[4]} onApply={vi.fn()} />);
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Apply settings' })).toBeNull());
  });
});
