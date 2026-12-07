import { chromium } from '@playwright/test';
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

const base = process.env.SARA_STUDIO_URL || 'http://127.0.0.1:5173';
const output = process.env.SARA_BROWSER_CHECK_DIR || '/tmp/sara-studio-browser-check';
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  ...(process.env.SARA_CHROMIUM_PATH ? { executablePath: process.env.SARA_CHROMIUM_PATH } : {}),
  headless: true,
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'],
});
const checks = {};
const errors = [];
const requests = [];
try {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  await context.grantPermissions(['microphone'], { origin: base });
  await context.addInitScript(() => {
    window.__saraMicCalls = 0; window.__saraStreams = [];
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (...args) => {
      window.__saraMicCalls += 1;
      const stream = await original(...args); window.__saraStreams.push(stream); return stream;
    };
  });
  const page = await context.newPage();
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('request', (request) => requests.push({ url: request.url(), method: request.method() }));
  await page.goto(base, { waitUntil: 'networkidle' });
  await page.screenshot({ path: path.join(output, 'desktop-initial.png'), fullPage: true });
  const modelRequests = () => requests.filter(({ url }) => /\/models\/|huggingface\.co|\/onnx\/|\.onnx(?:$|\?)/.test(url));
  checks.no_model_fetch_on_initial_visit = modelRequests().length === 0;
  checks.no_mic_request_before_click = await page.evaluate(() => window.__saraMicCalls === 0);
  assert.ok(checks.no_model_fetch_on_initial_visit && checks.no_mic_request_before_click);

  await page.getByRole('button', { name: 'Start recording', exact: true }).click();
  await page.getByRole('button', { name: 'Stop recording', exact: true }).first().waitFor();
  await page.waitForTimeout(1200);
  await page.getByRole('button', { name: 'Stop recording', exact: true }).first().click();
  await page.getByRole('button', { name: 'Remove audio', exact: true }).waitFor();
  checks.mic_started_only_by_click = await page.evaluate(() => window.__saraMicCalls === 1);
  checks.mic_tracks_stopped = await page.evaluate(() => window.__saraStreams.every((stream) => stream.getTracks().every((track) => track.readyState === 'ended')));
  checks.recording_did_not_start_models = modelRequests().length === 0;
  assert.ok(checks.mic_started_only_by_click && checks.mic_tracks_stopped && checks.recording_did_not_start_models);
  await page.getByRole('button', { name: 'Remove audio', exact: true }).click();

  await page.getByRole('button', { name: /Models on demand/ }).click();
  await page.getByRole('dialog').waitFor();
  await page.keyboard.press('Escape');
  checks.model_details_do_not_load_models = modelRequests().length === 0;
  await page.getByRole('tab', { name: 'Record', exact: true }).focus();
  await page.keyboard.press('End');
  checks.keyboard_tab_navigation = await page.getByRole('tab', { name: 'Text', exact: true }).getAttribute('aria-selected') === 'true';
  assert.ok(checks.keyboard_tab_navigation && checks.model_details_do_not_load_models);

  await page.getByRole('button', { name: 'College life', exact: false }).click();
  checks.example_fills_input_only = (await page.locator('#native-text').inputValue()).includes('Python project') && modelRequests().length === 0;
  assert.ok(checks.example_fills_input_only);
  await page.setViewportSize({ width: 390, height: 844 });
  checks.mobile_has_no_horizontal_overflow = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
  await page.screenshot({ path: path.join(output, 'mobile-initial.png'), fullPage: true });
  assert.ok(checks.mobile_has_no_horizontal_overflow);

  await page.setViewportSize({ width: 1440, height: 1000 });
  const input = 'WhatsApp: फ़ैज़, पुस्तकालय, छतरी! https://example.com/दुनिया';
  await page.locator('#native-text').fill(input);
  await page.route('**/models/romanizer/manifest.json', async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 900));
    await route.continue().catch(() => {});
  });
  await page.getByRole('button', { name: 'Make it Roman', exact: true }).click();
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();
  await page.getByRole('status').filter({ hasText: 'Canceled.' }).waitFor();
  checks.cancel_returns_without_fabricated_output = await page.locator('.roman-output').count() === 0;
  await page.unroute('**/models/romanizer/manifest.json');
  assert.ok(checks.cancel_returns_without_fabricated_output);
  await page.getByRole('button', { name: 'Make it Roman', exact: true }).click();
  await page.locator('.roman-output').waitFor({ timeout: 120000 });
  const actual = await page.locator('.roman-output').innerText();
  checks.actual_trained_model_output = actual === 'WhatsApp: faiz, pustakalaya, chhatri! https://example.com/दुनिया';
  checks.source_kept_exact = await page.locator('.original-transcript p').innerText() === input;
  assert.ok(checks.actual_trained_model_output && checks.source_kept_exact);
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Save test details' }).click()]);
  const resultFile = path.join(output, 'real-roman-test.json'); await download.saveAs(resultFile);
  const result = JSON.parse(await readFile(resultFile, 'utf8'));
  checks.real_neural_fallback_used = result.roman.neuralWords > 0 && result.roman.modelId === 'sara-indicxlit-roman-style-v1';
  assert.ok(checks.real_neural_fallback_used);
  await page.screenshot({ path: path.join(output, 'desktop-real-result.png'), fullPage: true });
  checks.no_remote_post_requests = requests.every(({ method }) => method === 'GET' || method === 'HEAD');
  checks.no_uncaught_browser_errors = errors.length === 0;
  assert.ok(checks.no_remote_post_requests && checks.no_uncaught_browser_errors);
  const receipt = { scope: 'Browser functional smoke, not language accuracy', browser: await browser.version(), base, checks, checksPassed: Object.keys(checks).length, errors, realResult: result, requests, simulatedMicrophoneForLifecycleTest: true };
  await writeFile(path.join(output, 'browser-check-receipt.json'), JSON.stringify(receipt, null, 2));
  console.log(JSON.stringify({ checks, actual, neuralWords: result.roman.neuralWords, output }, null, 2));
} finally { await browser.close(); }
