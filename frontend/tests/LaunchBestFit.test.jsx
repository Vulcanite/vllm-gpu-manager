import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { LaunchModel } from '../src/pages/LaunchModel.jsx';
import { Layout } from '../src/components/Layout.jsx';
import { getBestFit, startModel } from '../src/lib/api.js';

vi.mock('../src/lib/api.js', async (original) => ({ ...await original(), getBestFit: vi.fn(), startModel: vi.fn() }));
const profiles = [{ purpose: 'conversation', label: 'Conversation', preferred_context: 32768 }, { purpose: 'custom', label: 'Custom', preferred_context: 0 }];
const response = {
  status: 'limited_context', proposal: { gpus: 1, gpu_ids: [3], parallelism_mode: 'tensor', mem_util: '0.60', max_len: 8192 },
  targets: { context_outcome: 'below_preferred', workload_outcome: 'met_under_assumptions' }, resources: [], reasons: ['Current memory budget.'], warnings: [], assumptions: { description: 'One request.' }, calculated_at: '2026-12-08T10:00:00Z',
};
const props = {
  gpus: [{ id: 3, name: 'GPU', memory_total: 8 * 1024 ** 3, memory_free: 8 * 1024 ** 3 }],
  downloadedModels: [{ name: 'test/model', size: '4 GiB' }], activeModels: [],
  launchConfig: { best_fit_profiles: profiles }, fetchData: vi.fn(), notify: vi.fn(),
};
afterEach(cleanup);
beforeEach(() => { vi.clearAllMocks(); localStorage.clear(); getBestFit.mockResolvedValue({ data: response }); });
const open = async () => {
  render(<MemoryRouter><LaunchModel {...props} /></MemoryRouter>);
  await userEvent.click(screen.getByRole('button', { name: 'Deploy Server' }));
  const dialog = screen.getByRole('dialog');
  fireEvent.change(within(dialog).getByLabelText('Downloaded Model'), { target: { value: 'test/model' } });
  await userEvent.click(within(dialog).getByRole('button', { name: 'Best fit' }));
  return dialog;
};
it('integrates explicit Apply with existing fields and command review, without starting a model', async () => {
  const dialog = await open();
  fireEvent.change(within(dialog).getByLabelText('Port'), { target: { value: '9000' } });
  await userEvent.click(within(dialog).getByRole('button', { name: 'Calculate settings' }));
  await within(dialog).findByRole('button', { name: 'Apply settings' });
  expect(within(dialog).getByLabelText('Max Context Length').value).toBe('32768');
  expect(startModel).not.toHaveBeenCalled();
  await userEvent.click(within(dialog).getByRole('button', { name: 'Apply settings' }));
  expect(within(dialog).getByLabelText('Max Context Length').value).toBe('8192');
  expect(within(dialog).getByLabelText('Memory Utilization').value).toBe('0.60');
  expect(within(dialog).getByLabelText('Port').value).toBe('9000');
  await userEvent.click(within(dialog).getByRole('button', { name: 'Deploy Server' }));
  expect(screen.getByRole('heading', { name: 'Review Deploy Command' })).toBeTruthy();
  expect(screen.getByText(/--max-model-len 8192/).textContent).toContain('--gpu-memory-utilization 0.60');
  expect(startModel).not.toHaveBeenCalled();
});
it('aborts and discards a proposal when a sizing field changes in the real dialog', async () => {
  const dialog = await open();
  await userEvent.click(within(dialog).getByRole('button', { name: 'Calculate settings' }));
  await within(dialog).findByRole('button', { name: 'Apply settings' });
  const signal = getBestFit.mock.calls[0][1];
  fireEvent.change(within(dialog).getByLabelText('Max Context Length'), { target: { value: '4096' } });
  expect(signal.aborted).toBe(true);
  expect(within(dialog).queryByRole('button', { name: 'Apply settings' })).toBeNull();
  expect(startModel).not.toHaveBeenCalled();
});
it('removes the catalog navigation while retaining Models', () => {
  render(<MemoryRouter><Layout /></MemoryRouter>);
  expect(screen.queryByRole('link', { name: 'Recommended' })).toBeNull();
  expect(screen.getByRole('link', { name: 'Models' }).getAttribute('href')).toBe('/launch');
});

it('Enter in an assistant input calculates instead of submitting deployment', async () => {
  const dialog = await open();
  fireEvent.change(within(dialog).getByLabelText('Purpose'), { target: { value: 'custom' } });
  const input = within(dialog).getByLabelText('Requested context (exact tokens)');
  fireEvent.change(input, { target: { value: '12345' } });
  input.focus(); await userEvent.keyboard('{Enter}');
  await within(dialog).findByRole('button', { name: 'Apply settings' });
  expect(screen.queryByRole('heading', { name: 'Review Deploy Command' })).toBeNull();
  expect(startModel).not.toHaveBeenCalled();
});
