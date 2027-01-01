import { accessSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { welcomeSources } from './welcome.mjs';
import { PRODUCT_NAME } from './lib.mjs';

export function assertDesktopProduct(product) {
  // applicationName keeps its first value: the CLI, data folder and URL protocol of existing installs hang off it.
  if (product.nameShort !== PRODUCT_NAME || product.nameLong !== PRODUCT_NAME ||
      product.applicationName !== 'synapse' || product.defaultChatAgent) {
    throw new Error(`Expected the ${PRODUCT_NAME} identity without a default chat provider`);
  }
}

// Retain the upstream CSS paths and embed our shipped PNG without an external image dependency.
export function brandWorkbench(root, logo) {
  const workbench = join(root, 'src/vs/workbench');
  const read = file => readFileSync(join(workbench, file), 'utf8');
  const welcome = 'contrib/welcomeGettingStarted';
  if (read('workbench.common.main.ts').includes('welcomeOnboarding.contribution.js') ||
      read(welcome + '/browser/startupPage.ts').includes('IOnboardingService') ||
      read(welcome + '/browser/gettingStarted.ts').includes('experimentalOnboarding') ||
      !read(welcome + '/common/gettingStartedContent.ts').includes('command:builderforce.newAiProject')) {
    throw new Error('Expected the BuilderForce starter without the sign-in overlay');
  }
  const content = welcome + '/common/gettingStartedContent.ts';
  const page = welcome + '/browser/gettingStarted.ts';
  const sources = welcomeSources(read(content), read(page));
  writeFileSync(join(workbench, content), sources.content);
  writeFileSync(join(workbench, page), sources.page);
  const paths = ['media/code-icon.svg', ...['dark', 'light', 'hcDark', 'hcLight'].map(
    theme => 'parts/editor/media/letterpress-' + theme + '.svg')];
  for (const path of paths) {
    const opacity = path.startsWith('media/') ? 1 : 0.28;
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 256 256" width="256" height="256"><image width="256" height="256" opacity="${opacity}" xlink:href="data:image/png;base64,${logo.toString('base64')}"/></svg>`;
    const target = join(workbench, 'browser', path);
    accessSync(target);
    writeFileSync(target, svg);
  }
}
