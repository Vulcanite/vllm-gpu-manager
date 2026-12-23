import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { LaunchModel } from '../src/pages/LaunchModel.jsx';
import { removeModel, startModel } from '../src/lib/api.js';

vi.mock('../src/lib/api.js', async (original) => ({ ...await original(), startModel: vi.fn(), removeModel: vi.fn() }));
const props = {
  gpus: [{ id: 0, name: 'GPU', memory_total: 8 * 1024 ** 3, memory_free: 8 * 1024 ** 3 }],
  downloadedModels: [{ name: 'test/model', size: '4 GiB' }],
  activeModels: [{
    container_id: 'old-id', container_name: 'vllm-model-8000', model: 'test/model', port: '8000', state: 'exited', gpu_ids: '0', api_key_mode: 'none',
    launch_spec: { model: 'test/model', port: 8000, gpus: 1, gpu_ids: '0', mem_util: '0.5' },
  }],
  launchConfig: {}, proxyEnabled: true, fetchData: vi.fn(), notify: vi.fn(),
};
afterEach(cleanup);
beforeEach(() => { vi.clearAllMocks(); localStorage.clear(); });

const update = async () => {
  render(<MemoryRouter><LaunchModel {...props} /></MemoryRouter>);
  await userEvent.click(screen.getByRole('button', { name: 'Edit' }));
  const form = screen.getByRole('dialog').querySelector('form');
  await userEvent.click(within(form).getAllByRole('button').find((button) => button.type === 'submit'));
  await userEvent.click(screen.getByRole('button', { name: 'Update Server' }));
};

it('updates a server in one request and never removes the old container itself', async () => {
  startModel.mockResolvedValue({});
  await update();
  expect(startModel).toHaveBeenCalledTimes(1);
  expect(startModel.mock.calls[0][0]).toMatchObject({ model: 'test/model', port: 8000, replace_container_id: 'old-id' });
  expect(removeModel).not.toHaveBeenCalled();
});

it('stays in edit mode when the update is rejected, so a retry still replaces the container', async () => {
  startModel.mockRejectedValue(new Error('needs more memory'));
  await update();
  expect(await screen.findByText(/needs more memory/)).toBeTruthy();
  expect(screen.getByText(/This stopped container will be removed and recreated/)).toBeTruthy();
  expect(removeModel).not.toHaveBeenCalled();
});
