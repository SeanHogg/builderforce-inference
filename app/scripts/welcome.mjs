// Native Welcome uses its own Start list before the extension activates. Ship the new
// strings with the shell, since upstream language packs cannot know these entries.
export const actions = [
  { key: 'offline', icon: 'deviceDesktop', command: 'trainingCoach', argument: 'offline' },
  { key: 'online', icon: 'cloud', command: 'trainingCoach', argument: 'online' },
  { key: 'train', icon: 'beaker', command: 'newAiProject', argument: 'ai-optimization' },
  { key: 'code', icon: 'code', command: 'newSession' },
  { key: 'project', icon: 'folderOpened', command: 'selectProject' },
  // Upstream's own browser, behind the network guard (app/overlay).
  { key: 'browser', icon: 'globe', shellCommand: 'workbench.action.browser.open' },
];

export const messages = {
  en: {
    offline: ['Offline coaching with a local model', 'Use a model on this computer for coaching.'],
    online: ['Online coaching with a frontier model', 'Choose a hosted model for coaching over the internet.'],
    train: ['Train another model', 'Start an optimization project in Model Studio.'],
    code: ['Start a coding session', 'Open a new coding conversation in BuilderForce.'],
    project: ['Open an existing project', 'Choose one of your BuilderForce projects.'],
    browser: ['Open the protected browser', 'Visit local apps and the sites you approve.'],
  },
  de: {
    offline: ['Offline-Coaching mit lokalem Modell', 'Ein Modell auf diesem Computer für das Coaching nutzen.'],
    online: ['Online-Coaching mit Spitzenmodell', 'Ein gehostetes Modell für das Coaching über das Internet auswählen.'],
    train: ['Weiteres Modell trainieren', 'Ein Optimierungsprojekt in Model Studio starten.'],
    code: ['Programmiersitzung starten', 'Ein neues Gespräch zum Programmieren in BuilderForce öffnen.'],
    project: ['Bestehendes Projekt öffnen', 'Eines Ihrer BuilderForce-Projekte auswählen.'],
    browser: ['Geschützten Browser öffnen', 'Lokale Apps und freigegebene Websites besuchen.'],
  },
  es: {
    offline: ['Guía sin conexión con un modelo local', 'Recibe orientación de un modelo en este equipo.'],
    online: ['Guía en línea con un modelo avanzado', 'Elige un modelo alojado en la nube para recibir orientación.'],
    train: ['Entrenar otro modelo', 'Inicia un proyecto de optimización en Model Studio.'],
    code: ['Iniciar una sesión de programación', 'Abre una conversación sobre programación en BuilderForce.'],
    project: ['Abrir un proyecto existente', 'Elige uno de tus proyectos de BuilderForce.'],
    browser: ['Abrir el navegador protegido', 'Visita aplicaciones locales y los sitios que apruebes.'],
  },
  fr: {
    offline: ['Coaching hors ligne avec un modèle local', 'Utilisez un modèle sur cet ordinateur pour le coaching.'],
    online: ['Coaching en ligne avec un modèle de pointe', 'Choisissez un modèle hébergé pour le coaching en ligne.'],
    train: ['Entraîner un autre modèle', 'Créez un projet d’optimisation dans Model Studio.'],
    code: ['Démarrer une session de programmation', 'Ouvrez une discussion sur la programmation dans BuilderForce.'],
    project: ['Ouvrir un projet existant', 'Choisissez un de vos projets BuilderForce.'],
    browser: ['Ouvrir le navigateur protégé', 'Consultez les applications locales et les sites que vous approuvez.'],
  },
  zh: {
    offline: ['离线辅导（本地模型）', '使用此计算机上的模型获得辅导。'],
    online: ['在线辅导（前沿模型）', '选择托管模型，通过互联网获得辅导。'],
    train: ['训练另一个模型', '在 Model Studio 中启动优化项目。'],
    code: ['开始编程会话', '在 BuilderForce 中开始新的编程对话。'],
    project: ['打开现有项目', '选择一个已有的 BuilderForce 项目。'],
    browser: ['打开受保护的浏览器', '访问本地应用和您批准的网站。'],
  },
};

function replaceOnce(source, anchor, replacement) {
  if (source.split(anchor).length !== 2) throw new Error('Expected one Welcome anchor: ' + anchor);
  return source.replace(anchor, () => replacement);
}

const commandId = ({ command, shellCommand }) => shellCommand ?? 'builderforce.' + command;

export function assertWelcomeCommands(manifest) {
  const commands = manifest.contributes?.commands;
  const provided = new Set(Array.isArray(commands) ? commands.map(item => item?.command) : []);
  const required = new Set(actions.filter(action => action.command).map(commandId));
  const missing = [...required].filter(id => !provided.has(id));
  if (missing.length) {
    throw new Error(`BuilderForce VSIX ${manifest.version ?? '(unknown version)'} lacks Synapse Welcome commands: ${missing.join(', ')}. Supply an updated BuilderForce VSIX.`);
  }
}

function renderEntry(action) {
  const { key, icon, argument } = action;
  const query = argument ? '?' + encodeURIComponent(JSON.stringify([argument])) : '';
  return `	{
		id: 'synapse.${key}',
		title: synapseLabels.${key}[0],
		description: synapseLabels.${key}[1],
		icon: Codicon.${icon},
		when: '!isWeb',
		content: { type: 'startEntry', command: 'command:${commandId(action)}${query}' }
	},`;
}

export function welcomeSources(content, page) {
  const nls = "import { localize } from '../../../../nls.js';";
  const start = 'export const startEntries: GettingStartedStartEntryContent = [';
  const starter = 'this.categoriesSlide.querySelector(\'button[x-dispatch="selectStartEntry:builderforce.newAiProject"]\')';
  const catalog = `const synapseCatalog = ${JSON.stringify(messages, null, '\t')} as const;
const synapseLocale = language.toLowerCase().split('-')[0];
const synapseLabels = Object.hasOwn(synapseCatalog, synapseLocale)
	? synapseCatalog[synapseLocale as keyof typeof synapseCatalog] : synapseCatalog.en;`;
  content = replaceOnce(content, nls, nls + "\nimport { language } from '../../../../base/common/platform.js';");
  content = replaceOnce(content, start, [catalog, '', start, ...actions.map(renderEntry)].join('\n'));
  // Keep every native file action accessible after adding the use cases.
  page = replaceOnce(page, 'limit: 10,', 'limit: startEntries.length,');
  // Only emit the existing Windows startup smoke signal once all the buttons are in the DOM.
  const buttons = actions.map(({ key }) => starter.replace('builderforce.newAiProject', 'synapse.' + key));
  page = replaceOnce(page, starter, [starter, ...buttons].join(' &&\n\t\t\t'));
  return { content, page };
}
