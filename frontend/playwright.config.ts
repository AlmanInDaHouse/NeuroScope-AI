import {defineConfig} from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  timeout: 90000,
  expect: {timeout: 7000},
  workers: 1,
  use: {baseURL: 'http://127.0.0.1:8766', channel: 'chrome', viewport: {width: 1440, height: 1000},
    launchOptions: {args: ['--enable-gpu', '--use-angle=d3d11']}},
  webServer: {
    cwd: '..',
    command: '.venv\\Scripts\\python.exe -m uvicorn neuroscope.api:app --host 127.0.0.1 --port 8766 --ws-max-size 65536',
    url: 'http://127.0.0.1:8766/api/status',
    timeout: 45000,
  },
  reportSlowTests: null,
});
