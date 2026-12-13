import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SettingsPage } from '../src/pages/SettingsPage.jsx';
import { getSettings, saveSettings } from '../src/lib/api.js';

vi.mock('../src/lib/api.js', () => ({
  getSettings: vi.fn(),
  saveSettings: vi.fn(),
  getVllmAPIKey: vi.fn(),
  getErrorDetail: (error, fallback) => error?.message || fallback,
}));

const settings = (hfCache) => ({ hf_cache: hfCache, server_bind_ip: '127.0.0.1', vllm_image: 'vllm/vllm-openai:v0.23.0' });

afterEach(cleanup);
beforeEach(() => vi.clearAllMocks());

describe('Settings save message', () => {
  it('reports the normalized Hugging Face cache path the server saved', async () => {
    getSettings.mockResolvedValueOnce({ data: settings('/data/hf') });
    saveSettings.mockResolvedValue({ data: { status: 'success', hf_cache: '/data/models' } });
    getSettings.mockResolvedValueOnce({ data: settings('/data/models') });
    const notify = vi.fn();
    render(<SettingsPage fetchData={vi.fn()} notify={notify} />);
    const input = await screen.findByLabelText('Hugging Face Model Directory');
    await waitFor(() => expect(input.disabled).toBe(false));
    const user = userEvent.setup();
    await user.clear(input);
    await user.type(input, '/data/models/hub');
    await user.click(screen.getByRole('button', { name: 'Save directory' }));
    await waitFor(() => expect(notify).toHaveBeenCalled());
    expect(saveSettings.mock.calls[0][0]).toMatchObject({ hf_cache: '/data/models/hub' });
    expect(notify).toHaveBeenLastCalledWith('Settings saved. Hugging Face cache path normalized to /data/models.');
  });

  it('reports a plain success when the path was saved unchanged', async () => {
    getSettings.mockResolvedValue({ data: settings('/data/hf') });
    saveSettings.mockResolvedValue({ data: { status: 'success', hf_cache: '/data/hf' } });
    const notify = vi.fn();
    render(<SettingsPage fetchData={vi.fn()} notify={notify} />);
    const input = await screen.findByLabelText('Hugging Face Model Directory');
    await waitFor(() => expect(input.disabled).toBe(false));
    await userEvent.setup().click(screen.getByRole('button', { name: 'Save directory' }));
    await waitFor(() => expect(notify).toHaveBeenCalled());
    expect(notify).toHaveBeenLastCalledWith('Settings saved successfully.');
  });
});
